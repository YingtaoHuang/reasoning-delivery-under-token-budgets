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
for face,file in [('R','Arial'),('B','Arial Bold')]:
    fm.registerFont(TTFont(face,os.path.join(os.environ.get('FIG_FONT_DIR','/System/Library/Fonts/Supplemental'),file)+'.ttf'))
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
def draw(canvas):
    global c
    c=canvas;c.saveState()
    rect(0,0,W,H,white)
    label(3,20,'a','Qwen3-1.7B   /   One decoding step, repeated until EOS or the token limit')
    snow(703,14);txt(720,20,'Frozen weights',15,'B',base)
    dot(864,14,6,green);txt(878,20,'LoRA',15,'B',green)
    path([(944,14),(985,14)],stop,2,True,True);txt(994,20,'Activation swap',15,'B',stop)
    # Autoregressive feedback, separate from the training signals below.
    path([(1166,99),(1193,99),(1193,41),(79,41),(79,68)],base,2,True)
    rect(407,29,382,23,white);mid(598,47,'Append the next token and run the model again',15,'B',base)
    txt(6,87,'Question + prefix',16,'B')
    txt(6,112,'… 1 + 201 = 202',16)
    arrow(132,102,154,102)
    mat(158,78,7,4,base,7)
    mid(171,150,'Embed',15)
    arrow(187,102,211,102)
    left=218;step=19.7
    mid(490,69,'28 decoder blocks     /     attention then MLP in every block',16,'B')
    for i in range(28):
        x=left+i*step;hot=i in (14,16)
        poly([(x,84),(x+6,78),(x+18,78),(x+12,84)],'#B3D4EB')
        poly([(x+12,84),(x+18,78),(x+18,124),(x+12,130)],'#658FAB')
        rect(x,84,12,22,'#ACD2ED')
        rect(x,107,12,23,stop if hot else base)
        if i in [0,4,8,12,14,16,20,24,27]:mid(x+7,149,str(i),15,'B',stop if hot else gray)
    arrow(772,102,797,102)
    # Softmax readout drawn as a fan and probability bars.
    for i in range(4):
        for j in range(6):path([(803,81+14*i),(838,70+13*j)],divider,.85)
    for i in range(4):dot(803,81+14*i,4,base)
    for i in range(6):dot(838,70+13*i,4.5,ink)
    mid(821,164,'LM head',15)
    arrow(848,102,879,102)
    for i,w in enumerate([35,17,61,10,22,9]):rect(885,71+i*11,w,7,base if i!=2 else stop)
    mid(915,164,'Logits',15)
    arrow(951,102,978,102)
    txt(987,82,'Next token',16,'B')
    txt(987,105,'“But”  →  think again',16,'B',base)
    txt(987,131,'</think>  →  answer',16,'B',green)
    txt(987,157,'EOS  →  finish',16,'B')
    # Keep the heatmap on the exact same x axis as the decoder.
    for i in (14,16):
        x=left+i*step+7
        path([(x,154),(x,184)],stop,1.5,True,True)
    rect(0,168,204,70,ice)
    txt(7,185,'Last-position swap',16,'B')
    txt(7,207,'Attention output',15)
    txt(7,230,'MLP output',15)
    data=read('fig1_data.json')
    for j,key in enumerate(['self_attn','mlp']):
        for i in range(28):
            v=data[key][i]
            swatch(left+i*step,189+23*j,step-1,22,v)
            if j and i in (14,16):
                c.setStrokeColor(HexColor(ink));c.setLineWidth(2);c.rect(left+i*step,H-234,step-1,22,stroke=1,fill=0)
    txt(6,260,'Change in closing log odds   /   32 dev prefixes',15,'B')
    txt(402,260,'−10',15)
    for i in range(70):swatch(437+2*i,248,2.1,12,(i-35)/3.5)
    txt(585,260,'+10 nats',15)
    path([(771,221),(797,221)],stop,2,True,True)
    rect(801,180,399,504,ice)
    label(813,204,'c','Swap one output on identical tokens')
    txt(815,237,'Suffix adapter',15,'B',stop)
    txt(815,301,'Frozen base',15,'B',base)
    snow(932,295,9)
    for y,col in [(232,stop),(295,base)]:
        arrow(950,y,981,y,col)
        for x,i in [(998,14),(1080,16)]:
            dot(x,y,17,col);mid(x,y+5,str(i),15,'B',white)
        arrow(1015,y,1063,y,col);arrow(1097,y,1124,y,col)
    txt(1131,237,'Donor',15,'B',stop)
    txt(1131,300,'Close?',15,'B',base)
    for x in (998,1080):path([(x,250),(x,277)],stop,2,True,True)
    txt(815,269,'One MLP at a time',15,'R',gray)
    path([(814,326),(1186,326)],divider,1)
    label(813,352,'d','Mix the MLP 16 outputs')
    txt(816,378,'Immediate closes on Hard-100',15,'B')
    for v in [0,50,100]:
        y=512-v*1.14
        path([(860,y),(1171,y)],divider,1)
        txt(849,y+5,str(v),14.5,'R',gray,'right')
    for i in range(5):mid(864+i*75,534,str(i*25)+'%',14.5,'R')
    for stem,col in [('okay_nl',stop),('okay_comma',base)]:
        pts=[]
        for i,key in enumerate(['base','quarter','half','threequarter','donor']):
            v=data[stem][i]
            pts.append((864+i*75,512-v*1.14))
        path(pts,col,2.7,False,stem=='okay_comma')
        for x,y in pts:
            if stem=='okay_comma':rect(x-3.3,y-3.3,6.6,6.6,col)
            else:dot(x,y,4.5,col)
    txt(871,429,'Okay + newline',16,'B',stop);txt(1141,392,'99',16,'B',stop)
    txt(1007,501,'Okay + comma',16,'B',base);txt(1170,503,'0',16,'B',base)
    mid(1011,556,'Share of donor activation',15.5)
    path([(814,571),(1186,571)],divider,1)
    txt(816,596,'Does the effect of MLP 14 pass through 16?',16,'B')
    txt(816,621,'Okay + newline   /   Hard-100',15,'R',gray)
    txt(816,647,'Swap MLP 14 alone',15.5);txt(1082,647,'34 closes',16,'B',stop)
    txt(816,672,'Also restore base MLP 16',15.5);txt(1082,672,'3 closes',16,'B',base)
    # Open one block into residual paths, cache, and a low-rank projection.
    rect(0,274,783,184,'#F1F6FA')
    label(6,296,'b','Inside each decoder block')
    txt(321,296,'LoRA on Q, K, V, O and gate, up, down',15,'B',green)
    txt(7,370,'x',17,'B')
    path([(24,364),(49,364),(49,311),(263,311),(263,353)],base,1.6,True)
    path([(23,364),(55,364)],gray,1.5)
    for i,l in enumerate('QKV'):
        y=336+i*28
        dot(87,y,12,base);mid(87,y+5,l,14,'B',white);dot(98,y-7,4.6,green)
        path([(55,364),(55,y),(74,y)],gray,1.3,True)
        arrow(100,y,126,364)
    mat(135,343,6,6,base,7,True)
    arrow(179,364,201,364)
    dot(214,364,12,base);mid(214,369,'O',14,'B',white);dot(225,357,4.6,green)
    arrow(227,364,252,364);plus(263,364)
    path([(273,364),(293,364),(293,311),(478,311),(478,353)],base,1.6,True)
    path([(274,364),(298,364)],gray,1.5)
    for y,l in [(339,'Gate'),(387,'Up')]:
        path([(298,364),(298,y),(313,y)],gray,1.4,True)
        txt(318,y+5,l,15,'B',base);dot(360,y-5,4.5,green)
        path([(365,y),(380,y),(380,364)],gray,1.4)
    dot(380,364,8,white);mid(380,370,'×',21,'B');arrow(390,364,408,364)
    txt(410,370,'Down',15,'B',base);dot(457,356,4.5,green)
    plus(478,364);arrow(488,364,508,364)
    mid(170,403,'Causal attention',15,'B')
    mid(387,411,'Gated MLP',15,'B')
    mat(71,417,2,9,base,7);mat(71,434,2,9,'#619CC2',7)
    path([(104,364),(104,412),(119,412),(119,417)],base,1.3,True)
    path([(87,404),(87,409),(41,409),(41,442),(70,442)],base,1.3,True)
    path([(134,425),(144,425),(144,443),(134,443)],base,1.2)
    path([(144,433),(229,433),(229,388),(177,388)],base,1.5,True)
    txt(241,441,'KV cache at each layer',15,'B',base)
    txt(149,424,'K',12,'B',base);txt(149,450,'V',12,'B',base)
    path([(521,307),(521,446)],divider,1)
    mid(654,321,'Each projection',15.5)
    path([(535,361),(575,361)],gray,1.6,True)
    mat(582,342,6,6,base,6);snow(636,358,10)
    txt(653,364,'W',16,'B',base)
    arrow(675,361,717,361);plus(728,361)
    arrow(738,361,767,361)
    path([(560,361),(560,412),(588,412)],green,1.7,True)
    poly([(590,392),(620,406),(620,418),(590,432)],green)
    poly([(645,406),(675,392),(675,432),(645,418)],green)
    arrow(620,412,644,412,green)
    path([(675,412),(728,412),(728,373)],green,1.7,True)
    mid(604,449,'A',15,'B',green);mid(662,449,'B',15,'B',green)
    txt(688,438,'rank 16',15,'B',green)
    # Position axis for training and replay.
    label(5,482,'e','Token positions   /   Training losses vs. the writer gate at inference')
    txt(9,508,'Verified drafts at 512, 1,024 and 1,536 tokens supply training pairs.',15.5)
    mid(311,539,'Reasoning prefix',15,'B',base);mid(476,539,'Answer',15,'B',green)
    txt(555,539,'MATH  /  3 seeds',15,'B',gray)
    for j,(name,col) in enumerate([('PADT',green),('CF-DPO',purple),('Suffix only',stop),('Gated writer',green)]):
        y=559+j*31;txt(10,y+5,name,16,'B',col)
        if j==0:
            rect(151,y-11,277,23,pale);mid(290,y+5,'Match base distribution',15,'B',base)
            rect(430,y-11,94,23,mint);mid(477,y+5,'Fit suffix',15,'B',green)
            txt(555,y+5,'57.3% autonomous',15.5,'B',green)
        if j==1:
            path([(152,y),(299,y)],purple,2)
            mid(225,y-4,'Same tokens',14,'R',purple)
            for yy in [y-7,y+7]:path([(299,y),(322,yy),(348,yy)],purple,1.6,True)
            txt(357,y+5,'Stop vs continue',15,'B',purple)
            txt(555,y+5,'55.3% autonomous',15.5,'B',purple)
        if j==2:
            path([(153,y),(426,y)],gray,1.5,False,True)
            mid(290,y-4,'No prefix loss',14,'R',gray)
            rect(430,y-11,94,23,warm);mid(477,y+5,'Fit suffix',15,'B',stop)
            txt(555,y+5,'1/32 dev  →  donor in c',15.5,'B',stop)
        if j==3:
            snow(144,y,9);levels(161,y-9,[1]*12,base,pale,17,18)
            levels(401,y-9,[1]*6,green,mint,17,18)
            path([(399,y-15),(399,y+12)],green,2)
            txt(555,y+5,'30 finish, 20 correct (dev)',15.5,'B',green)
    mid(271,682,'Base KV through k − 2',15,'B',base)
    mid(461,682,'LoRA on at k − 1',15,'B',green)
    path([(0,690),(1200,690)],divider,1)
    txt(6,711,'Separate decision test',16,'B',purple)
    txt(196,711,'Same prefix + fixed cue',15.5)
    arrow(370,706,401,706,purple)
    txt(412,711,'Commit, continue, verify or restart?',15,'B',purple)
    arrow(686,706,710,706,purple)
    txt(721,711,'Continuing repairs 6 and loses 5 of 30 dev drafts at token 1,024.',15.5)
    c.restoreState()
if __name__=='__main__':
    pdf=Canvas(str(ROOT/'Figure_1.pdf'),pagesize=(W,H))
    pdf.setTitle('Learning to Stop | Figure 1');draw(pdf);pdf.showPage();pdf.save()
