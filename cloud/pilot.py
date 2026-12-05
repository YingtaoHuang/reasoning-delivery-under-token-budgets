"""Prepare and validate the cloud RSR pilot. GPU imports are deliberately lazy."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path, algorithm='sha256', git_blob=False):
    h = hashlib.new(algorithm)
    if git_blob:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_assets(root):
    manifest = root / 'bundle_manifest.json'
    if manifest.exists():
        for name, expected in read(manifest)['sha256'].items():
            path = root / name
            require(path.is_file() and digest(path) == expected, f'Bundle hash mismatch: {name}')
    upstream = read(root / 'reports/assets_manifest.json')
    for entry in upstream:
        name = entry['local_path']
        if name.startswith(('third_party/', 'data/raw/Qwen3-1.7B/')):
            require(digest(root / name) == entry['sha256'], f'Upstream hash mismatch: {name}')
    pool = root / 'data/processed/pilot'
    manifest = read(pool / 'pool_manifest.json')
    split_ids = {}
    for split in ['train', 'dev', 'test']:
        name = f'{split}_candidates.json'
        require(digest(pool / name) == manifest['sha256'][name], f'Pool hash mismatch: {name}')
        rows = read(pool / name)
        groups = {}
        for row in rows:
            a = row['audit']
            require(row['id'] == a['candidate_id'], 'Candidate ID mismatch')
            require(a['split'] == split and a['canonical_problem_row'], 'Split/canonical mismatch')
            require(a['format_ok'] and a['answer_check'] == 'reference_match', 'Unchecked candidate')
            require(a['input_tokens'] <= manifest['max_input_tokens'], 'Overlength candidate')
            require(not a['math500_text_overlap'], 'Benchmark overlap')
            require(hashlib.sha256(row['messages'][-1]['content'].encode()).hexdigest() == a['assistant_sha256'], 'Answer hash mismatch')
            groups.setdefault(a['problem_id'], []).append(row)
        for group in groups.values():
            k = manifest['candidates_per_problem']
            require(len(group) == k and len({r['audit']['source'] for r in group}) == k, 'Teacher count mismatch')
            require(len({r['audit']['assistant_sha256'] for r in group}) == k, 'Duplicate solution')
        require(len(groups) == manifest['splits'][split]['problems'], 'Problem count mismatch')
        require(len(rows) == manifest['splits'][split]['candidates'], 'Candidate count mismatch')
        split_ids[split] = set(groups)
    require(not (split_ids['train'] & split_ids['dev'] or split_ids['train'] & split_ids['test'] or
                 split_ids['dev'] & split_ids['test']), 'Cross-split problem overlap')
    smoke = read(pool / 'scoring_smoke.json')
    require(digest(pool / 'scoring_smoke.json') == manifest['sha256']['scoring_smoke.json'], 'Smoke hash mismatch')
    require(smoke == read(pool / 'train_candidates.json')[:200], 'Smoke must be first 50 training problems')
    require(len(smoke) == 200 and len({r['audit']['problem_id'] for r in smoke}) == 50, 'Smoke size mismatch')
    return {'status': 'passed', 'splits': manifest['splits'], 'smoke_candidates': len(smoke)}


def verify_model(root):
    spec = read(root / 'cloud/model_files.json')
    plan = read(root / 'configs/pilot_plan.json')
    require(spec['repo_id'] == plan['model_id'] and spec['revision'] == plan['model_revision'], 'Model revision mismatch')
    model = root / 'models/Qwen3-1.7B'
    for entry in spec['files']:
        path = model / entry['path']
        require(path.is_file() and path.stat().st_size == entry['size'], f'Missing/incomplete model file: {path}')
        if entry['lfs_sha256']:
            actual = digest(path)
            expected = entry['lfs_sha256']
        else:
            actual = digest(path, 'sha1', git_blob=True)
            expected = entry['git_blob_sha1']
        require(actual == expected, f'Model hash mismatch: {path}')
    # An identical tokenizer/template is essential for reusing the CPU audit.
    for name in ['tokenizer.json', 'tokenizer_config.json']:
        require(digest(model / name) == digest(root / 'data/raw/Qwen3-1.7B' / name), f'Tokenizer changed: {name}')
    return model


def download_model(root):
    from huggingface_hub import snapshot_download
    spec = read(root / 'cloud/model_files.json')
    model = root / 'models/Qwen3-1.7B'
    snapshot_download(repo_id=spec['repo_id'], revision=spec['revision'],
                      allow_patterns=[entry['path'] for entry in spec['files']],
                      local_dir=model, max_workers=2)
    verify_model(root)
    write(model / 'download_verified.json', {'repo_id': spec['repo_id'], 'revision': spec['revision'],
                                            'status': 'all pinned file hashes verified'})


def response_positions(ids, header, end):
    starts = [i for i in range(len(ids) - len(header) + 1) if ids[i:i + len(header)] == header]
    require(len(starts) == 1, 'Expected exactly one assistant header')
    start = starts[0] + len(header)
    stops = [i for i in range(start, len(ids) - len(end) + 1) if ids[i:i + len(end)] == end]
    require(len(stops) == 1 and stops[0] > start, 'Missing/ambiguous assistant end')
    return list(range(start, stops[0]))


def preflight_rows(root, rows):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(root / 'data/raw/Qwen3-1.7B', local_files_only=True)
    header = t.encode('<|im_start|>assistant\n', add_special_tokens=False)
    end = t.encode('<|im_end|>', add_special_tokens=False)
    expected = {}
    for row in rows:
        require(row['id'] not in expected, 'Duplicate candidate ID')
        ids = t.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=False)
        require(len(ids) == row['audit']['input_tokens'] and len(ids) <= 8192, 'Length audit mismatch; refusing truncation')
        expected[row['id']] = response_positions(ids, header, end)
    return expected


def validate_results(expected, metrics_path, inferred_path):
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    inferred = [json.loads(line) for line in inferred_path.read_text().splitlines() if line.strip()]
    for rows in [metrics, inferred]:
        ids = [r['sample_id'] for r in rows]
        require(len(ids) == len(set(ids)) and set(ids) == set(expected), 'Missing/extra/duplicate RSR result IDs')
    lookup = {r['sample_id']: r for r in metrics}
    for record in inferred:
        cid = record['sample_id']
        positions = record['resp_token_positions']
        require(positions == expected[cid], f'Truncated or incorrect response span: {cid}')
        n = len(positions)
        require(n > 0 and all(len(record[k]) == n for k in ['ranks', 'nlls', 'probs']), 'Token vector length mismatch')
        require(all(isinstance(x, int) and 1 <= x <= 100 for x in record['ranks']), 'Invalid ranks')
        require(all(math.isfinite(x) and x >= -1e-4 for x in record['nlls']), 'Invalid NLLs')
        require(all(math.isfinite(x) and 0 <= x <= 1 for x in record['probs']), 'Invalid probabilities')
        m = lookup[cid]
        require(m['resp_token_length'] == n, 'Metric response length mismatch')
        ratio = sum(record['ranks']) / max(sum(record['nlls']), 1e-12)
        require(math.isfinite(m['rank_surprisal_ratio']) and math.isclose(ratio, m['rank_surprisal_ratio'], rel_tol=1e-8), 'RSR formula mismatch')
        for key in ['avg_rank_clip', 'avg_surprisal']:
            require(math.isfinite(m[key]), 'Non-finite sample metric')
    return {'status': 'passed', 'candidates': len(metrics),
            'response_tokens': sum(len(p) for p in expected.values()),
            'all_response_spans_complete': True, 'rsr_formula_checked': True}


def stop_process(process):
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def time_limit(args):
    require(math.isfinite(args.max_minutes) and args.max_minutes > 0, 'Time limit must be finite and positive')
    if args.billing == 'hourly':
        require(all(x is not None and math.isfinite(x) and x > 0 for x in [args.hourly_rate, args.remaining_budget]), 'Hourly billing requires positive rate and remaining budget')
        require(args.remaining_budget <= 40, 'Pilot remaining budget must not exceed RMB 40')
    else:
        require(args.hourly_rate is None and args.remaining_budget is None, 'Colab compute units cannot be represented as an hourly RMB rate')
    seconds = args.max_minutes * 60
    if args.billing == 'hourly':
        seconds = min(seconds, args.remaining_budget / args.hourly_rate * 3600)
    return seconds


def verify_prior(root):
    prior = root / 'data/processed/pilot/prior_smoke'
    manifest = read(prior / 'manifest.json')
    for name, expected in manifest['sha256'].items():
        require(digest(prior / name) == expected, f'Prior smoke hash mismatch: {name}')
    run = read(prior / 'run.json')
    require(run['status'] == 'passed', 'Prior smoke failed')
    require(run['model_revision'] == read(root / 'configs/pilot_plan.json')['model_revision'], 'Prior model revision differs')
    rows = read(prior / 'input.json')
    require(rows == read(root / 'data/processed/pilot/scoring_smoke.json'), 'Prior smoke differs from local pool')
    require(run['input_sha256'] == digest(prior / 'input.json'), 'Prior input hash mismatch')
    expected = preflight_rows(root, rows)
    check = validate_results(expected, prior / 'scores.jsonl', prior / 'inferred.jsonl')
    require(check == read(prior / 'validation.json'), 'Prior validation mismatch')
    return prior


def merge_training_scores(root):
    prior = verify_prior(root)
    remaining = root / 'outputs/cloud/remainder'
    run = read(remaining / 'run.json')
    plan = read(root / 'configs/pilot_plan.json')
    require(run['status'] == 'passed' and run['model_revision'] == plan['model_revision'], 'Remainder scoring not complete')
    train = read(root / 'data/processed/pilot/train_candidates.json')
    require(read(remaining / 'input.json') == train[200:], 'Remainder inputs differ from training pool')
    require(run['input_sha256'] == digest(remaining / 'input.json'), 'Remainder input hash mismatch')
    new_metrics = remaining / 'rsr/_sample_metrics/qwen3-1.7b/input.jsonl'
    check = validate_results(preflight_rows(root, train[200:]), new_metrics,
                             remaining / 'rsr/_inferred_data/qwen3-1.7b/input.jsonl')
    require(check == read(remaining / 'validation.json'), 'Remainder validation differs')
    old_stats, new_stats = read(prior / 'worker_stats.json'), read(remaining / 'worker_stats.json')
    require(old_stats['status'] == new_stats['status'] == 'passed', 'Worker failed')
    require(all(old_stats[k] == new_stats[k] for k in ['torch','cuda']), 'Scoring software differs')
    records = [json.loads(line) for path in [prior / 'scores.jsonl', new_metrics]
               for line in path.read_text().splitlines() if line.strip()]
    ids = [r['sample_id'] for r in records]
    require(len(ids) == len(set(ids)) == len(train) == 400, 'Missing or duplicate scores in merge')
    require(set(ids) == {r['id'] for r in train}, 'Merged scores do not cover full training pool')
    by_id = {r['sample_id']: r for r in records}
    out = root / 'outputs/pilot100'
    out.mkdir(parents=True, exist_ok=True)
    merged = out / 'merged_scores.jsonl'
    merged.write_text(''.join(json.dumps(by_id[r['id']]) + '\n' for r in train))
    provenance = {'status':'passed', 'problems':100, 'candidates':400,
        'model_revision':plan['model_revision'], 'train_pool_sha256':digest(root / 'data/processed/pilot/train_candidates.json'),
        'prior_scores_sha256':digest(prior / 'scores.jsonl'), 'new_scores_sha256':digest(new_metrics),
        'merged_scores_sha256':digest(merged), 'prior_source':read(prior / 'manifest.json')['source_archive'],
        'prior_gpu':old_stats['gpu'], 'remainder_gpu':new_stats['gpu'],
        'hardware_matches':old_stats['gpu'] == new_stats['gpu'], 'torch':new_stats['torch'], 'cuda':new_stats['cuda'],
        'selection_only_no_training':True}
    write(out / 'merged_provenance.json', provenance)
    for k in [2,3]:
        subprocess.run([sys.executable, str(root / 'scripts/select_data.py'),
            '--pool',str(root / 'data/processed/pilot/train_candidates.json'), '--scores',str(merged),
            '--output',str(out / f'selected_top{k}'), '--top-k',str(k)], check=True)
    return provenance


def score(root, args):
    verify_assets(root)
    limit_seconds = time_limit(args)
    verify_model(root)
    smoke_path = root / 'data/processed/pilot/scoring_smoke.json'
    if args.stage == 'smoke':
        gate = read(root / 'outputs/cloud/tiny/run.json')
        require(gate['status'] == 'passed' and gate['smoke_sha256'] == digest(smoke_path), 'Run tiny successfully on this pool first')
    rows = read(smoke_path)
    if args.stage == 'remainder':
        verify_prior(root)
        train = read(root / 'data/processed/pilot/train_candidates.json')
        require(train[:200] == rows and len(train) == 400, 'Unexpected training pool')
        rows = train[200:]
        require(not ({r['id'] for r in rows} & {r['id'] for r in train[:200]}), 'Remainder overlaps prior pool')
    if args.stage == 'tiny':
        # Exercise the memory-heavy cases immediately; these four are not four full problems.
        rows = sorted(rows, key=lambda r: (-r['audit']['input_tokens'], r['id']))[:4]
    expected = preflight_rows(root, rows)
    out = root / 'outputs/cloud' / args.stage
    require(not out.exists(), f'{out} already exists; preserve/rename the old run before retrying')
    out.mkdir(parents=True)
    write(out / 'input.json', rows)
    write(out / 'expected_positions.json', expected)
    plan = read(root / 'configs/pilot_plan.json')
    info = {'stage': args.stage, 'status': 'running', 'model_revision': plan['model_revision'],
            'smoke_sha256': digest(smoke_path), 'input_sha256': digest(out / 'input.json'),
            'candidate_count': len(rows), 'billing_mode': args.billing, 'hourly_rate_rmb': args.hourly_rate,
            'remaining_budget_rmb_at_start': args.remaining_budget,
            'time_limit_seconds': limit_seconds,
            'started_utc': datetime.now(timezone.utc).isoformat(),
            'cost_scope': ('worker wall time only; excludes setup, download, idle time and storage; does not shut down cloud instance'
                           if args.billing == 'hourly' else
                           'Colab compute units: monetary cost unknown; manually record units and payment conversion; time limit only, no RMB cap enforcement')}
    write(out / 'run.json', info)
    env = dict(os.environ)
    env.setdefault('CUDA_VISIBLE_DEVICES', '0')
    env['HF_HUB_OFFLINE'] = '1'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    command = [sys.executable, '-u', str(root / 'cloud/score_worker.py'), '--run-dir', str(out)]
    started = time.monotonic()
    process = None
    error = None
    try:
        with (out / 'worker.log').open('w') as log:
            process = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            print('Running; log:', out / 'worker.log', flush=True)
            while process.poll() is None:
                if time.monotonic() - started >= info['time_limit_seconds']:
                    stop_process(process)
                    raise TimeoutError('Worker stopped at time/budget limit; instance is still running')
                time.sleep(.5)
        require(process.returncode == 0, f'Worker failed ({process.returncode}); inspect worker.log')
        check = validate_results(expected, out / 'rsr/_sample_metrics/qwen3-1.7b/input.jsonl',
                                 out / 'rsr/_inferred_data/qwen3-1.7b/input.jsonl')
        stats = read(out / 'worker_stats.json')
        require(stats['status'] == 'passed', 'Worker did not complete')
        write(out / 'validation.json', check)
        info['status'] = 'passed'
    except BaseException as exc:
        if process is not None and process.poll() is None:
            stop_process(process)
        info['status'] = 'failed'
        error = exc
        info['error'] = str(exc)
    finally:
        info['elapsed_seconds'] = round(time.monotonic() - started, 3)
        info['estimated_worker_cost_rmb'] = (round(info['elapsed_seconds'] / 3600 * args.hourly_rate, 4)
                                              if args.billing == 'hourly' else None)
        write(out / 'run.json', info)
    print(json.dumps(info, indent=2), flush=True)
    if error:
        raise error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('verify')
    commands.add_parser('download')
    commands.add_parser('verify-prior')
    commands.add_parser('merge-train')
    preflight = commands.add_parser('preflight')
    preflight.add_argument('--gpu', action='store_true')
    preflight.add_argument('--pool', choices=['smoke','train'], default='smoke')
    run = commands.add_parser('score')
    run.add_argument('--stage', choices=['tiny', 'smoke', 'remainder'], required=True)
    run.add_argument('--billing', choices=['hourly', 'colab'], default='hourly')
    run.add_argument('--hourly-rate', type=float, help='Actual GPU rental rate in RMB/hour; required for hourly billing')
    run.add_argument('--remaining-budget', type=float, help='Remaining pilot RMB after setup/download/idle and previous runs; required for hourly billing')
    run.add_argument('--max-minutes', type=float, default=15)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == 'verify':
        print(json.dumps(verify_assets(root), indent=2))
    elif args.command == 'download':
        verify_assets(root)
        download_model(root)
        print('Pinned model files verified.')
    elif args.command == 'verify-prior':
        verify_assets(root)
        verify_prior(root)
        print('Prior 50 problems / 200 scores revalidated.')
    elif args.command == 'merge-train':
        verify_assets(root)
        print(json.dumps(merge_training_scores(root), indent=2))
    elif args.command == 'preflight':
        verify_assets(root)
        name = 'train_candidates.json' if args.pool == 'train' else 'scoring_smoke.json'
        rows = read(root / 'data/processed/pilot' / name)
        expected = preflight_rows(root, rows)
        result = {'status': 'passed', 'candidates': len(expected), 'truncation': False}
        if args.gpu:
            verify_model(root)
            import torch
            require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expose exactly one NVIDIA GPU')
            require(torch.cuda.is_bf16_supported(), 'BF16 support required')
            # Exercise the installed wheel against the actual host driver.
            probe = torch.ones((16, 16), device='cuda', dtype=torch.bfloat16)
            product = probe @ probe
            torch.cuda.synchronize()
            require(torch.isfinite(product).all().item(), 'CUDA BF16 computation failed')
            result.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda)
        print(json.dumps(result, indent=2))
    else:
        score(root, args)


if __name__ == '__main__':
    main()
