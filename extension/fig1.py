"""Shared vector artwork for the IEEE article and the widescreen poster."""
from pathlib import Path
from statistics import mean
import json, math
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, Color
from reportlab.lib.utils import simpleSplit

ROOT=Path(__file__).resolve().parent
import os
fonts=Path(os.getenv('FIG_FONT_DIR','/System/Library/Fonts'))
for idx,face in enumerate(['R','B','I']):
    fm.registerFont(TTFont(face,str(fonts/'Helvetica.ttc'),subfontIndex=idx))
for face,name in [('M','Times New Roman Italic'),('T','Times New Roman')]:
    fm.registerFont(TTFont(face,str(fonts/'Supplemental'/(name+'.ttf'))))
W,H=1200,718
ink='#102C45'; gray='#455F73'; base='#225A93'; pale='#E5EFF9'; white='#FFFFFF'
stop='#AE4226'; warm='#FCEADE'; green='#006D62'; mint='#DCF2EB'; divider='#B5C6CF'
purple='#65408C'; lilac='#F0EAF8'; ice='#F3F7FA'
def read(f):return json.loads((ROOT/f).read_text())
def dot(x,y,r,col):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,stroke=0,fill=1)
def rect(x,y,w,h,col,edge=None,r=0,lw=1.4):
    c.setFillColor(HexColor(col));c.setStrokeColor(HexColor(edge or col));c.setLineWidth(lw)
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=int(bool(edge)))
def txt(x,y,s,size=17,font='R',col=ink,align='left',maxw=None):
    if '→' in s:
        left,right=s.split('→')
        gap=size*1.15
        boundary=x+fm.stringWidth(left,font,size)
        txt(x,y,left,size,font,col)
        path([(boundary,y-size*.32),(boundary+gap,y-size*.32)],col,1.5,True)
        txt(boundary+gap,y,right,size,font,col)
        return
    assert all(ord(char) in fm.getFont(font).face.charToGlyph for char in s),s
    length=fm.stringWidth(s,font,size)
    if maxw and length>maxw: raise ValueError((s,length,maxw))
    x-=length*{'left':0,'mid':.5,'right':1}[align]
    assert x>=-1 and x+length<=W+1,(s,x,length)
    c.setFillColor(HexColor(col)); c.setFont(font,size); c.drawString(x,H-y,s)
def mid(x,y,s,size=17,font='B',col=ink,maxw=None):txt(x,y,s,size,font,col,'mid',maxw)
def path(pts,col=gray,lw=1.8,arrow=False,dash=False):
    c.saveState();c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.setLineJoin(1)
    if dash:c.setDash([5,4])
    p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    c.drawPath(p)
    if arrow:
        x0,y0=pts[-2];a=math.atan2(y-y0,x-x0)
        p=c.beginPath();p.moveTo(x,H-y)
        for b in [a+.46,a-.46]:p.lineTo(x-9*math.cos(b),H-y+9*math.sin(b))
        p.close();c.setFillColor(HexColor(col));c.drawPath(p,stroke=0,fill=1)
    c.restoreState()
def arrow(x,y,u,v,col=gray):path([(x,y),(u,v)],col,2,True)
def node(x,y,w,s,fill=pale,col=base,size=17,h=32):
    rect(x,y,w,h,fill,col,5,1.3);mid(x+w/2,y+h/2+size*.34,s,size,'B',col,w-8)
def blend(v):
    a=HexColor('#EEF2F5');b=HexColor(stop if v>=0 else base);w=min(abs(v)/10,1)
    return Color(*[(1-w)*getattr(a,k)+w*getattr(b,k) for k in ('red','green','blue')])
def swatch(x,y,w,h,v):
    c.setFillColor(blend(v));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def label(x,y,letter,s):
    txt(x,y,letter,19,'B')
    txt(x+26,y,s,16.3,'B')
def chip(x,y,w,s,bg=pale,stroke=base,h=31,size=16):
    rect(x,y,w,h,bg,stroke,4,1.25)
    mid(x+w/2,y+h/2+size*.34,s,size,'B',ink,w-6)
def fork(x,y,dx,ys,col=base):
    path([(x,y),(dx-15,y)],col)
    path([(dx-15,min(*ys,y)),(dx-15,max(*ys,y))],col)
    dot(dx-15,y,3.5,col)
    for yy in ys:arrow(dx-15,yy,dx,yy,col)
def levels(x,y,values,stroke,fill,w=18,h=22):
    for i,color in enumerate(values):
        rect(x+i*(w+3),y,w,h,fill if color else white,stroke,2,1.2)

def snow(x,y,r=10):
    for i in range(6):
        a=i*math.pi/3;u,v=math.cos(a),math.sin(a)
        path([(x,y),(x+r*u,y+r*v)],base,1.7)
        for d in [-1,1]:
            path([(x+.55*r*u,y+.55*r*v),(x+r*(.79*u+d*.24*v),y+r*(.79*v-d*.24*u))],base,1.35)
def poly(pts,col):
    c.setFillColor(HexColor(col));p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    p.close();c.drawPath(p,stroke=0,fill=1)
def plus(x,y,col=ink):
    dot(x,y,10,col);dot(x,y,8.4,white)
    for a,b in [(5,0),(0,5)]:path([(x-a,y-b),(x+a,y+b)],col,1.6)
def mat(x,y,n,m,col,step=7,causal=False):
    for i in range(n):
        for j in range(m):
            if not causal or j<=i:rect(x+j*step,y+i*step,step-1,step-1,col if (i*3+j)%4 else divider)
colors=dict(a=base,b=green,c=purple,d=stop,e=base)
def mark(x,y,k,r=11):
    dot(x,y,r,colors[k]);mid(x,y+5,k,16,'B',white)
def section(x,y,k,title):
    mark(x+12,y-6,k,12)
    txt(x+33,y,title,19,'B',colors[k])
def op(x,y,sign):
    dot(x,y,9,ink);dot(x,y,7.7,white);mid(x,y+5,sign,16,'B')
def vector(x,y,col):
    for i,c0 in enumerate([col,divider,col,col,divider,col]):rect(x+i*7,y,6,10,c0)
def wedge(x,y,w=24,h=14):
    for j,ax in enumerate([x,x+w+12]):
        l,r=(h,5) if not j else (5,h)
        poly([(ax,y-l),(ax+w,y-r),(ax+w,y+r),(ax,y+l)],green)
    arrow(x+w,y,x+w+12,y,green)
def lossrow(x,y,n,w,bg,edge,caption,c0):
    for i in range(n):
        rect(x+i*w,y,w-1,22,bg,edge,1,.6)
    sw=fm.stringWidth(caption,'B',14.5)
    rect(x+(w*n-sw)/2-3,y+1,sw+6,20,bg)
    mid(x+w*n/2,y+16,caption,14.5,'B',c0)
def draw(canvas):
    global c
    c=canvas;c.saveState()
    rect(0,0,W,H,white)
    section(4,23,'a','Why can training on the ending change the beginning?')
    snow(609,17,9);txt(625,23,'Frozen base',15,'B',base)
    path([(750,17),(788,17)],green,1.8,True,True);txt(796,23,'Training update',15,'B',green)
    path([(940,17),(978,17)],stop,1.8,True,True);txt(986,23,'Activation swap',15,'B',stop)
    # Forward computation, followed by the return loop for each emitted token.
    path([(1174,73),(1190,73),(1190,37),(85,37),(85,51)],base,1.6,True)
    rect(814,29,151,17,white);mid(890,42,'Append next token',14,'B',base)
    c.drawImage(str(ROOT/'qwen-logo.png'),6,H-83,98,30,mask='auto')
    txt(98,76,'3-1.7B',16,'B')
    txt(9,106,'… 1 + 201 = 202',16,'B')
    arrow(156,73,183,73)
    for i,col in enumerate((base,'#7495B1',base)):vector(188,57+i*12,col)
    mid(207,106,'Embed',15)
    arrow(233,73,265,73)
    rect(268,48,456,69,ice,None,5)
    mat(282,55,6,6,base,6,True)
    txt(329,78,'Attention',16,'B',base);mid(349,108,'Q, K, V, O',15,'R',base)
    arrow(415,73,590,73)
    txt(599,78,'MLP',16,'B',base)
    txt(659,78,'× 28',15,'B',gray)
    mid(651,108,'Gate, up, down',14.5,'R',base)
    mid(493,62,'Frozen blocks',14.5,'B',base)
    dot(405,97,4,green);dot(584,97,4,green)
    path([(405,97),(422,97)],green,1.5)
    path([(565,97),(584,97)],green,1.5)
    mid(494,102,'LoRA projections',15,'B',green)
    arrow(724,73,751,73)
    txt(761,79,'LM head',16,'B')
    arrow(834,73,862,73)
    for i,w in enumerate([45,19,13,20,7]):rect(869,54+8*i,w,6,base)
    mid(888,108,'Logits',15)
    arrow(920,73,947,73)
    txt(954,64,'“But wait…”  →  think again',16,'B',base)
    txt(954,91,'</think>  →  write an answer',16,'B',ink)
    path([(284,94),(284,123),(173,123)],base,1.45,True)
    txt(10,128,'KV for Gated Writer',15,'B',base)
    path([(703,117),(703,124),(746,124)],stop,1.5,True,True)
    txt(755,129,'Patch MLP outputs',15,'B',stop)
    path([(1116,101),(1116,145)],gray,1.5,True)
    txt(1179,165,'Probe at 512, 1,024, 1,536 tokens',16,'B',ink,'right')
    arrow(906,159,864,159)
    txt(845,165,'Verify drafts',16,'B',ink,'right')
    path([(735,159),(703,159),(703,183),(657,183)],purple,1.7,True)
    path([(703,159),(703,146),(657,146)],green,1.7,True)
    txt(642,151,'PADT   /   prefix logits + verified ending',16,'B',green,'right')
    txt(642,188,'CF-DPO   /   paired continuation scores',16,'B',purple,'right')
    path([(329,147),(311,147),(311,183),(329,183)],gray,1.5)
    dot(311,165,3,green)
    path([(311,165),(305,165),(305,124),(494,124),(494,108)],green,1.7,True,True)
    txt(11,163,'Train separate adapters',15.5,'B',green)
    txt(11,186,'at the same projection sites',15.5,'R',gray)
    rect(0,203,1200,30,ink)
    mid(600,224,'Suffix-only training can trigger premature closure. Can we prevent it in training and trace it inside the decoder?',16.5,'B',white)
    for x,col in [(316,green),(923,stop)]:arrow(x,233,x,247,col)
    rect(0,249,634,132,'#EFF9F5',None,5)
    section(9,272,'b','PADT   /   Preserve earlier predictions')
    snow(29,305,9);txt(48,311,'Base',15.5,'B',base);txt(20,367,'Student',15.5,'B',green)
    for i,heights in enumerate([[7,17,10,4],[16,10,4,8],[5,9,17,7],[7,6,12,18],[16,5,9,10]]):
        x=119+i*55
        for j,h in enumerate(heights):
            rect(x+8*j,315-h,6,h,base)
            hs=h+[2,-2,1,-1][(i+j)%4]
            rect(x+8*j,368-hs,6,hs,green)
        path([(x-3,316),(x+32,316)],gray,1)
        path([(x-3,369),(x+32,369)],gray,1)
        arrow(x+15,319,x+15,345,base)
    mid(241,292,'Forward KL at every prefix position',14.5,'B',base)
    path([(393,280),(393,373)],gray,1.2,False,True)
    mid(513,293,'First verified ending',15.5,'B',green)
    mid(513,316,'</think> + answer',16,'R')
    arrow(513,322,513,342,green)
    lossrow(417,347,5,39,mint,'#80B8A6','Suffix cross-entropy',green)
    rect(0,388,634,139,'#F7F3FB',None,5)
    section(9,412,'c','CF-DPO   /   Rank two futures from the same prefix')
    for j,y in enumerate((443,495)):
        txt(18,y-4,['Early checkpoint','First success'][j],15.5,'B',purple)
        txt(18,y+16,['Wrong draft','Verified draft'][j],15,'R',gray)
        for i in range(4+2*j):rect(167+i*12,y-8,9,17,purple if i<4 else '#A285C0',None,1)
        path([(167+12*(4+2*j),y),(253,y)],purple,1.6)
        fork(253,y,278,[y-12,y+12],purple)
        for n,action in enumerate([['Continue to a verified answer','Stop now with a wrong answer'],['Keep thinking past the verified answer','Stop now with the verified answer']][j]):
            yy=y-12+n*24
            win=j==n
            if win:path([(285,yy),(290,yy+5),(300,yy-6)],green,2.6)
            else:
                for side in [-1,1]:path([(287,yy+5*side),(298,yy-5*side)],stop,2)
            txt(311,yy+5,action,15.5,'B' if win else 'R',green if win else gray)
    # Same input tokens, distinct donor/recipient runs and a second intervention.
    rect(648,249,552,278,'#FCF6F1',None,5)
    section(658,272,'d','Trace the premature close inside the decoder')
    txt(664,298,'Run the suffix-only adapter and frozen base on identical tokens.',15.5)
    for y,col,l in [(330,stop,'Suffix donor'),(394,base,'Frozen base')]:
        txt(666,y+5,l,15.5,'B',col)
        arrow(771,y,808,y,col)
        for x,i in [(825,14),(968,16)]:
            dot(x,y,16,col);mid(x,y+5,str(i),15,'B',white)
        arrow(841,y,951,y,col)
    for x in [825,968]:path([(x,347),(x,377)],stop,1.9,True,True)
    mid(896,366,'one swap',15,'B',stop)
    arrow(984,394,1020,394)
    txt(1032,399,'</think> first?',16,'B',base)
    txt(1011,328,'MLP output at',15,'R',gray);txt(1011,348,'the last position',15,'R',gray)
    path([(662,422),(1181,422)],divider,1)
    txt(664,446,'Test the path',15.5,'B',stop)
    txt(797,446,'Swap MLP 14, then restore the base MLP 16 output.',15)
    txt(664,477,'Test context',15.5,'B',stop)
    txt(797,477,'Mix donor 16 into the base at different strengths.',15)
    txt(797,505,'Compare “Okay” + newline with “Okay” + comma.',15)
    # Converging questions do not imply a serial inference pipeline.
    path([(317,527),(317,544),(365,544)],green,1.8,True)
    path([(924,527),(924,544),(850,544)],stop,1.8,True)
    mid(606,550,'Can we read an answer without changing the prefix?',17,'B')
    path([(0,560),(1200,560)],divider,1.3)
    section(6,585,'e','Gated Writer   /   Reuse frozen reasoning states')
    snow(23,641,9)
    for i in range(3):mat(39+i*4,623+i*6,3,11,[divider,'#83ACC8',base][i],7)
    fork(128,641,165,[611,670],base)
    txt(173,617,'Solver',16,'B',base);arrow(240,611,278,611,base)
    txt(291,617,'LoRA off',16,'B',base);arrow(379,611,430,611,base)
    txt(446,617,'Continue reasoning',16,'B',base)
    txt(173,676,'Writer',16,'B',green);arrow(239,670,278,670,green)
    wedge(287,670,28,16);arrow(363,670,393,670,green)
    txt(404,676,'Replay k − 1',16,'B',green);arrow(505,670,533,670,green)
    txt(544,676,'Predict k',16,'B',green)
    mid(323,648,'LoRA on',15,'B',green)
    txt(10,683,'Base KV',15,'B',base);txt(10,703,'through k − 2',15,'R',gray)
    txt(171,706,'The caller sets k. LoRA turns on at k − 1.',15.5,'R',gray)
    path([(656,575),(656,711)],divider,1.2)
    txt(681,585,'When should we trust a draft?',18.5,'B',purple)
    txt(681,611,'Separate controller test with a fixed cue, without the writer',15.5,'R',gray)
    txt(681,666,'Cued draft',16,'B');arrow(772,660,819,660,purple)
    txt(829,655,'Estimate gain',16,'B',purple);txt(829,676,'and token cost',16,'B',purple)
    fork(967,660,1026,[631,655,679,703],purple)
    for i,l in enumerate(['Commit','Continue','Verify','Restart']):txt(1036,637+24*i,l,15.5,'B')
    c.restoreState()
if __name__=='__main__':
    pdf=Canvas(str(ROOT/'Figure_1.pdf'),pagesize=(W,H))
    pdf.setTitle('Learning to Stop | Figure 1');draw(pdf);pdf.showPage();pdf.save()
