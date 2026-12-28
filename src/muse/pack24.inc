 unsigned* scratch24=nullptr;
 void pack24(int arm){
  if(!arm)return;
  size_t extra=0,largest=0;
  int count=0;
  for(int i=0;i<728;i++){
   auto t=m->w[i];int b=bytes24(t.type);
   if(!b||(arm==2&&t.type!=18&&t.type!=21&&t.type!=22))continue;
   int k=widths[i%14][0],n=widths[i%14][1];
   if(k<=0||k%512||n<4096||n%32||size_t(k/512)*n*b!=t.bytes||m->owned.at(i)!=t.data)
    throw std::runtime_error("pack24 shape");
   extra+=size_t(k/512)*n*((16-b%16)%16);
   largest=std::max(largest,t.bytes);++count;
  }
  if(count!=(arm==3?249:174)||largest!=57108480||extra!=(arm==3?369594368:289003520))
   throw std::runtime_error("pack24 inventory");
  size_t avail,total;
  check(cudaMemGetInfo(&avail,&total));
  if(avail<extra+3*largest+512ull*1024*1024)throw std::runtime_error("pack24 space");
  scratch24=static_cast<unsigned*>(m->alloc(largest));
  check(cudaMemset(bad,0,4));
  for(int i=0;i<728;i++){
   Weight& t=m->w[i];int b=bytes24(t.type);
   if(!b||(arm==2&&t.type!=18&&t.type!=21&&t.type!=22))continue;
   int k=widths[i%14][0],n=widths[i%14][1];
   int size=k/512*n*((b+15)&~15);
   auto dst=static_cast<unsigned*>(m->alloc(size));
   auto src=static_cast<const unsigned*>(t.data);
   layout24<false><<<(size+1023)/1024,256>>>(src,dst,k/512,n,b/4);
   layout24<true><<<(t.bytes+1023)/1024,256>>>(dst,scratch24,k/512,n,b/4);
   equal24<<<(t.bytes+1023)/1024,256>>>(src,scratch24,t.bytes/4,bad);
   int rows=16,bm=width22(t.type,k,n,rows);
   float* a=m->work;float* z=a+n*rows;
   fill22<<<(k*rows+255)/256,256>>>(z,k*rows);
   glimmer_quantize_q8_1(z,m->quant,k,rows,nullptr);
   if(!mat22(t.type,src,m->quant,a,k,n,rows,nullptr,bm)||!mat24(t.type,dst,m->quant,z,k,n,rows,nullptr,bm))
    throw std::runtime_error("pack24 compare launch");
   compare22<<<(n*rows+255)/256,256>>>(a,z,n*rows,bad);
   int mismatch;check(cudaMemcpy(&mismatch,bad,4,cudaMemcpyDeviceToHost));
   if(mismatch)throw std::runtime_error("pack24 mismatch");
   check(cudaFree(m->owned[i]));m->owned[i]=dst;m->owned.pop_back();
   t.data=dst;t.type+=1000;
  }
 }
