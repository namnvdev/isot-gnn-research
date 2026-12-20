"""Combine graph panels for report V11, preserving the original graph images."""
import argparse
from pathlib import Path
from PIL import Image

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",required=True);ap.add_argument("--output",required=True)
    a=ap.parse_args();root=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    for name,groups in [('figure1',['G01','G02']),('figure2',['G03','G04'])]:
        ims=[Image.open(root/g/'preview.png').convert('RGB') for g in groups]
        canvas=Image.new('RGB',(sum(im.width for im in ims),max(im.height for im in ims)),'white')
        x=0
        for im in ims:canvas.paste(im,(x,0));x+=im.width
        canvas.thumbnail((3200,1600));canvas.save(out/(name+'.png'),optimize=True)
if __name__=="__main__":main()
