"""Scoring functions from the original evaluator."""
import re

def last_boxed(text):
    """Read balanced braces (including nested fractions) from final boxed answer."""
    if not isinstance(text, str):
        return None
    starts = list(re.finditer(r'\\boxed\s*\{', text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    for i in range(start, len(text)):
        # A literal escaped brace is not a TeX group delimiter.
        slashes = 0
        j = i - 1
        while j >= 0 and text[j] == '\\':
            slashes += 1
            j -= 1
        if slashes % 2:
            continue
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                answer = text[start:i].strip()
                return answer or None
    return None

def check_answer(reference, candidate):
    from math_verify import LatexExtractionConfig, parse, verify
    from math_verify.errors import TimeoutException
    try:
        gold = parse('\\boxed{' + reference + '}',
                     extraction_config=[LatexExtractionConfig()],
                     fallback_mode='no_fallback', parsing_timeout=1)
        pred = parse('\\boxed{' + candidate + '}',
                     extraction_config=[LatexExtractionConfig()],
                     fallback_mode='no_fallback', parsing_timeout=1)
        if not gold or not pred:
            return 'unparseable'
        return 'reference_match' if verify(gold, pred, timeout_seconds=1, raise_on_error=True) else 'reference_mismatch'
    except TimeoutException:
        return 'verification_timeout'
    except Exception as error:
        return 'verification_error:' + type(error).__name__

def grade_output(text,gold,thinking,eos_stopped,length_limit_hit):
    closed='</think>' in text
    final=text.rsplit('</think>',1)[-1] if closed else ('' if thinking else text)
    answer=last_boxed(final)
    status=check_answer(gold,answer) if answer is not None else 'no_final_boxed_answer'
    return {'boxed_answer':answer,'answer_check':status,'correct':status=='reference_match',
            'thinking_closed':closed,'length_limit_hit':bool(length_limit_hit),
            'incomplete_output':bool(not eos_stopped or (thinking and not closed) or answer is None)}
