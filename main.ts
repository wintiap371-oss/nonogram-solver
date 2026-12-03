import {readFileSync as R,writeFileSync as Wf,mkdirSync as M,readdirSync as L} from 'node:fs';
const CAP=1e9;
const SC=new Int32Array(72*40),SB=new Int32Array(72*40),Sz=new Int32Array(72),Sf=new Int8Array(72);
const buf=new Array(128);
let W,H,rows,cols;
function analyze(a,n,c,k){
  const st=k+1,N=(n+1)*st;
  SC.fill(0,0,N);SB.fill(0,0,N);
  SC[0]=1;SB[n*st]=1;
  for(let t=0;t<n;t++)Sz[t+1]=Sz[t]+(a[t]===0?1:0);
  const blk=(s,l)=>Sz[s+l]-Sz[s]===0;
  for(let i=1;i<=n;i++){
    SC[i*st]=a[i-1]!==1?SC[(i-1)*st]:0;
    for(let j=1;j<=k;j++){
      const L=c[j-1];
      let v=a[i-1]!==1?SC[(i-1)*st+j]:0;
      if(i>=L&&blk(i-L,L)){
        if(i-L===0){if(j===1)v+=1;}
        else if(a[i-L-1]!==1)v+=SC[(i-L-1)*st+j-1];
      }
      SC[i*st+j]=v>CAP?CAP:v;
    }
  }
  for(let i=n-1;i>=0;i--){
    SB[i*st]=(a[i]!==1&&SB[(i+1)*st])?1:0;
    for(let j=1;j<=k;j++){
      const L=c[k-j];
      SB[i*st+j]=((a[i]!==1&&SB[(i+1)*st+j])||(i+L<=n&&blk(i,L)&&((i+L===n)?j===1:(a[i+L]!==1&&SB[(i+L+1)*st+j-1]))))?1:0;
    }
  }
  const cnt=SC[n*st+k];
  if(!cnt)return 0;
  const Fp=(p,j)=>p===0?j===0:(a[p-1]!==1&&SC[(p-1)*st+j]>0);
  const Bp=(i,m)=>i===n?m===0:(a[i]!==1&&SB[(i+1)*st+m]>0);
  for(let p=0;p<n;p++){
    let e=0,f=0;
    if(a[p]!==1)for(let j=0;j<=k;j++)if(SC[p*st+j]>0&&SB[(p+1)*st+k-j]){e=1;break;}
    if(a[p]!==0)for(let j=0;j<k;j++){
      const L=c[j];
      for(let s=p-L+1;s<=p;s++)if(s>=0&&s+L<=n&&Fp(s,j)&&Bp(s+L,k-j-1)&&blk(s,L)){f=1;break;}
      if(f)break;
    }
    if(e&&!f)Sf[p]=0;
    else if(f&&!e)Sf[p]=1;
    else if(!e&&!f)return 0;
    else Sf[p]=-1;
  }
  return cnt;
}
function propagate(g,seeds){
  const dirty=new Uint8Array(H+W),q=[];
  if(seeds){for(const s of seeds){dirty[s]=1;q.push(s);}}
  else{dirty.fill(1);for(let i=0;i<H+W;i++)q.push(i);}
  for(let qi=0;qi<q.length;qi++){
    const li=q[qi],isRow=li<H,idx=isRow?li:li-H,n=isRow?W:H,cl=isRow?rows[idx]:cols[idx];
    for(let t=0;t<n;t++)buf[t]=g[isRow?idx*W+t:t*W+idx];
    const cnt=analyze(buf,n,cl,cl.length);
    if(!cnt)return false;
    for(let t=0;t<n;t++){
      const f=Sf[t];
      if(f>=0&&buf[t]===-1){
        g[isRow?idx*W+t:t*W+idx]=f;
        const o=isRow?H+t:t;
        if(!dirty[o]){dirty[o]=1;q.push(o);}
      }
    }
    dirty[li]=0;
  }
  return true;
}
const F=new Float64Array(72*40),B=new Float64Array(72*40);
const w0=new Float64Array(72),w1=new Float64Array(72),P1=new Float64Array(73),Z1=new Int32Array(73);
const A=new Float64Array(72),PA=new Float64Array(73);
const m0s=new Float64Array(72),m1s=new Float64Array(72);
function lineMsg(n,c,k,out){
  const st=k+1;
  P1[0]=1;Z1[0]=0;
  for(let t=0;t<n;t++){P1[t+1]=P1[t]*(w1[t]===0?1:w1[t]);Z1[t+1]=Z1[t]+(w1[t]===0?1:0);}
  const bw=(s,L)=>(Z1[s+L]-Z1[s]>0)?0:P1[s+L]/P1[s];
  F.fill(0,0,(n+1)*st);B.fill(0,0,(n+1)*st);
  F[0]=1;
  for(let i=1;i<=n;i++){
    F[i*st]=F[(i-1)*st]*w0[i-1];
    for(let j=1;j<=k;j++){
      const L=c[j-1];
      let v=F[(i-1)*st+j]*w0[i-1];
      if(i>=L){
        const pre=i-L===0?F[j-1]:F[(i-L-1)*st+j-1]*w0[i-L-1];
        v+=pre*bw(i-L,L);
      }
      F[i*st+j]=v;
    }
  }
  B[n*st]=1;
  for(let i=n-1;i>=0;i--){
    B[i*st]=B[(i+1)*st]*w0[i];
    for(let j=1;j<=k;j++){
      const L=c[k-j];
      let v=B[(i+1)*st+j]*w0[i];
      if(i+L<=n){
        const suf=i+L===n?(j===1?1:0):w0[i+L]*B[(i+L+1)*st+j-1];
        v+=bw(i,L)*suf;
      }
      B[i*st+j]=v;
    }
  }
  const tot=F[n*st+k];
  if(!(tot>0))return 0;
  const m0=m0s,m1=m1s;m0.fill(0,0,n);m1.fill(0,0,n);
  for(let p=0;p<n;p++){
    let s=0;
    for(let j=0;j<=k;j++)s+=F[p*st+j]*B[(p+1)*st+k-j];
    m0[p]=s;
  }
  for(let j=0;j<k;j++){
    const L=c[j];
    for(let s=0;s+L<=n;s++){
      const pre=s===0?(j===0?1:0):w0[s-1]*F[(s-1)*st+j];
      const suf=s+L===n?(k-j-1===0?1:0):w0[s+L]*B[(s+L+1)*st+k-j-1];
      A[s]=pre*bw(s,L)*suf;
    }
    PA[0]=0;
    for(let s=0;s+L<=n;s++)PA[s+1]=PA[s]+A[s];
    const last=n-L;
    for(let p=0;p<n;p++){
      const lo=Math.max(0,p-L+1),hi=Math.min(p,last);
      if(hi>=lo)m1[p]+=PA[hi+1]-PA[lo];
    }
  }
  for(let p=0;p<n;p++){
    const a=m0[p],b=w1[p]>0?m1[p]/w1[p]:0;
    out[p]=(a+b)>0?b/(a+b):0.5;
  }
  return tot;
}
const rMsg=new Float64Array(5000),cMsg=new Float64Array(5000),belief=new Float64Array(5000);
let fixed;
const tmp=new Float64Array(72);
function bpSweeps(rounds,damp){
  let maxCh=0;
  for(let s=0;s<rounds;s++){
    maxCh=0;
    for(let y=0;y<H;y++){
      for(let x=0;x<W;x++){
        const i=y*W+x;
        if(fixed[i]===1){w1[x]=1;w0[x]=0;}
        else if(fixed[i]===0){w1[x]=0;w0[x]=1;}
        else{let v=cMsg[i];v=v<1e-3?1e-3:v>1-1e-3?1-1e-3:v;w1[x]=v;w0[x]=1-v;}
      }
      const tot=lineMsg(W,rows[y],rows[y].length,tmp);
      if(!tot)return -1;
      for(let x=0;x<W;x++){
        const i=y*W+x;
        if(fixed[i]!==-1)continue;
        const nv=damp*tmp[x]+(1-damp)*rMsg[i];
        const ch=Math.abs(nv-rMsg[i]);if(ch>maxCh)maxCh=ch;
        rMsg[i]=nv;
      }
    }
    for(let x=0;x<W;x++){
      for(let y=0;y<H;y++){
        const i=y*W+x;
        if(fixed[i]===1){w1[y]=1;w0[y]=0;}
        else if(fixed[i]===0){w1[y]=0;w0[y]=1;}
        else{let v=rMsg[i];v=v<1e-3?1e-3:v>1-1e-3?1-1e-3:v;w1[y]=v;w0[y]=1-v;}
      }
      const tot=lineMsg(H,cols[x],cols[x].length,tmp);
      if(!tot)return -1;
      for(let y=0;y<H;y++){
        const i=y*W+x;
        if(fixed[i]!==-1)continue;
        const nv=damp*tmp[y]+(1-damp)*cMsg[i];
        const ch=Math.abs(nv-cMsg[i]);if(ch>maxCh)maxCh=ch;
        cMsg[i]=nv;
      }
    }
    if(maxCh<0.005)break;
  }
  for(let i=0;i<W*H;i++){
    if(fixed[i]!==-1){belief[i]=fixed[i];continue;}
    const a=rMsg[i]*cMsg[i],b=(1-rMsg[i])*(1-cMsg[i]);
    belief[i]=a+b>0?a/(a+b):0.5;
  }
  return maxCh;
}
function solve(){
  fixed=new Int8Array(W*H).fill(-1);
  rMsg.fill(0.5,0,W*H);cMsg.fill(0.5,0,W*H);belief.fill(0.5,0,W*H);
  const stack=[];
  let rounds=0,backs=0;
  for(;;){
    rounds++;
    if(rounds>150||backs>40)return false;
    const r=bpSweeps(12,0.5);
    let contra=(r<0);
    if(!contra&&!propagate(fixed,null))contra=true;
    if(contra){
      let done=false;
      while(stack.length){
        const fr=stack[stack.length-1];
        if(fr.flip<fr.batch.length){
          fixed.set(fr.snap);
          const cv=fr.batch[fr.batch.length-1-fr.flip];
          fixed[cv[0]]=1-cv[1];
          fr.flip++;backs++;
          rMsg.fill(0.5,0,W*H);cMsg.fill(0.5,0,W*H);
          done=true;break;
        }
        stack.pop();
      }
      if(!done)return false;
      continue;
    }
    let unk=0;for(let i=0;i<fixed.length;i++)if(fixed[i]===-1)unk++;
    if(unk===0)return true;
    const cands=[];
    for(let i=0;i<fixed.length;i++){
      if(fixed[i]!==-1)continue;
      cands.push([Math.abs(belief[i]-0.5),i,belief[i]>0.5?1:0]);
    }
    cands.sort((a,b)=>b[0]-a[0]||a[1]-b[1]);
    const batch=[];
    for(const cd of cands){
      if(batch.length>=200)break;
      if(cd[0]<0.4&&batch.length>0)break;
      batch.push(cd);
    }
    const snap=fixed.slice();
    for(const cd of batch)fixed[cd[1]]=cd[2];
    stack.push({snap,batch,flip:0});
  }
}
const IN=process.env.MAKEFUN_INPUT_DIR||'/input';
const OUT=process.env.MAKEFUN_OUTPUT_DIR||'/output';
for(const id of L(IN).sort()){
  let p;
  try{p=R(IN+'/'+id+'/puzzle.txt','utf8');}catch(e){continue;}
  const ls=p.split('\n');
  const wh=ls[0].trim().split(/\s+/);
  W=+wh[0];H=+wh[1];
  const clue=l=>{const s=(ls[l]||'').trim();return s?s.split(/\s+/).map(Number):[];};
  rows=[];cols=[];
  for(let y=0;y<H;y++)rows.push(clue(1+y));
  for(let x=0;x<W;x++)cols.push(clue(1+H+x));
  const ok=solve();
  let g;
  if(ok)g=fixed;
  else{
    g=new Int8Array(W*H);
    for(let i=0;i<W*H;i++)g[i]=belief[i]>0.5?1:0;
  }
  let s='';
  for(let y=0;y<H;y++){for(let x=0;x<W;x++)s+=g[y*W+x]?'#':'.';s+='\n';}
  M(OUT+'/'+id,{recursive:true});
  Wf(OUT+'/'+id+'/solution.txt',s);
}
