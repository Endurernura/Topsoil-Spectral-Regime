"""One neural fit on prepared LUCAS inputs."""
import argparse
from pathlib import Path
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=['cnn','mlp','transformer','cmome','sandcnn'])
    parser.add_argument('split')
    parser.add_argument('fold',type=int,choices=range(5))
    parser.add_argument('--tag',default='standard',choices=['raw','standard','sg','snv','absorbance'])
    parser.add_argument('--objective',default='base',choices=['base','log','weight','g2','dro'])
    args=parser.parse_args()
    import m2,texture,domains,sand
    a,k=args.split,args.fold
    Path('results').mkdir(exist_ok=True)
    if args.model=='cmome':
        if a in ('random','country','spatial'):
            for channels in (0,1):texture.texture((a,k,channels))
        else:domains.ext_tex(a,k)
    train=sand.fit if args.model=='sandcnn' else m2.fit3.fit
    train(args.model,a,args.objective,k,args.tag)
