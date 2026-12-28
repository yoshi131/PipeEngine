 int mode27=0,stored27=0;
 struct Entry27 {
  std::vector<int> prompt;
  int first;
  KV* data=nullptr;
  ~Entry27(){if(data)cudaFree(data);}
 };
 std::vector<std::unique_ptr<Entry27>> fifo27;
 static constexpr int limit27=2048,units27=2*(L*K+5*DK);
 static_assert(limit27<W-B && sizeof(KV)==2);
 void transfer27(Entry27& entry,bool restore){
  int n=int(entry.prompt.size());
  KV* slot=entry.data;
  auto copy=[&](KV* live,int pitch,int cols,int rows){
   size_t a=size_t(pitch)*sizeof(KV),b=size_t(cols)*sizeof(KV);
   check(cudaMemcpy2DAsync(restore?live:slot,restore?a:b,restore?slot:live,restore?b:a,b,rows,cudaMemcpyDeviceToDevice,nullptr));
   slot+=cols*rows;
  };
  for(int l=0;l<L;l++){
   int cap=l%4==3?C:W;
   copy(m->kv[l],cap,n,K);
   copy(m->kv[l]+cap*K,K,K,n);
  }
  for(auto d:dk){if(draft40)copy(d,W,n,DK);else copy(d,DK,DK,n);copy(d+W*DK,DK,DK,n);}
  if(slot-entry.data!=n*units27)throw std::runtime_error("cache size");
  check(cudaStreamSynchronize(nullptr));
 }
 bool restore27(const int* h,int n){
  if(!mode27||n>limit27)return false;
  for(auto& e:fifo27)if(int(e->prompt.size())==n&&std::equal(e->prompt.begin(),e->prompt.end(),h)){
   transfer27(*e,true);
   m->pos=reused=n;anchor=e->first;
   deferred=0;policy=Policy{};check(cudaMemset(bad,0,4));
   return true;
  }
  return false;
 }
 void save27(){
  int n=int(previous.size());
  if(!mode27||n<=0||n>limit27||reused==n)return;
  while(stored27+n>limit27){
   stored27-=int(fifo27.front()->prompt.size());fifo27.erase(fifo27.begin());
  }
  auto e=std::make_unique<Entry27>();
  e->prompt=previous;e->first=anchor;
  check(cudaMalloc(&e->data,size_t(n)*units27*sizeof(KV)));
  transfer27(*e,false);
  fifo27.push_back(std::move(e));stored27+=n;
 }
