 // One bounded host checkpoint, captured before the local rings wrap.
 std::vector<KV> checkpoint35;
 std::vector<int> tokens35;
 bool save35=false;
 void transfer35(bool restore){
  KV* slot=checkpoint35.data();
  auto rows=[&](KV* live,int pitch,int cols,int count){
   size_t a=size_t(pitch)*sizeof(KV),b=size_t(cols)*sizeof(KV);
   check(cudaMemcpy2D(restore?live:slot,restore?a:b,restore?slot:live,
          restore?b:a,b,count,restore?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost));
   slot+=size_t(cols)*count;
  };
  for(int l=0;l<L;l++){
   int cap=l%4==3?C:W;
   rows(m->kv[l],cap,W,K);
   rows(m->kv[l]+cap*K,K,K,W);
  }
  for(auto d:dk)rows(d,DK,DK,2*W);
  if(slot!=checkpoint35.data()+checkpoint35.size())throw std::runtime_error("snapshot size");
  check(cudaStreamSynchronize(nullptr));
 }
 void capture35(const int* prompt){
  static_assert(W%P18==0 && W==4096);
  tokens35.clear();
  try{
   checkpoint35.resize(size_t(W)*units27);
   tokens35.assign(prompt,prompt+W);
  }catch(const std::bad_alloc&){tokens35.clear();save35=false;return;}
  transfer35(false);
 }
 bool restore35(const int* h,int n){
  if(!save35||n<=W||tokens35.size()!=W||!std::equal(tokens35.begin(),tokens35.end(),h))return false;
  transfer35(true);
  reused=m->pos=W;deferred=0;policy=Policy{};started=false;anchor=-1;
  seed(h+W,n-W);
  return true;
 }
