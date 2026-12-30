from pathlib import Path
import subprocess, time,concurrent.futures,sys
url='https://huggingface.co/datasets/XayahHina/nerf_synthetic/resolve/b7e3565dc1c788adb81624aff73b4a989e88b1f1/nerf_synthetic.zip'
def fetch(shard):
    i,j=shard
    t=Path('parts')/str(i)
    if t.is_file() and t.stat().st_size==j-i:return
    for retry in range(3):
        r=subprocess.run(['curl','-fsSL','-r',f'{i}-{j-1}','--connect-timeout','15','--max-time','75','--max-filesize',str(j-i),'--output',str(t)+'.part',url+(f'?download=true&part={i}'if retry else ''),'-w','%{http_code}'],text=True,stdout=subprocess.PIPE)
        if r.returncode==0 and r.stdout=='206' and Path(str(t)+'.part').stat().st_size==j-i:
            Path(str(t)+'.part').rename(t);print(t,j-i,flush=True);return
        print('retry',i,r.returncode,r.stdout,flush=True);time.sleep(1)
    raise ValueError(shard)
if __name__=='__main__':
    Path('parts').mkdir(exist_ok=True)
    start,last={"train":(207988040,244282186),"val":(244282186,280582938),"test":(129408243,207913869)}[sys.argv[1]]
    step=4*1024**2
    with concurrent.futures.ThreadPoolExecutor(9) as ex:list(ex.map(fetch,[(i,min(i+step,last)) for i in range(start,last,step)]))
