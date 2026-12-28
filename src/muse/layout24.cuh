bool mat24(int,const void*,const void*,float*,int,int,int,cudaStream_t,int);
inline int bytes24(int q){return q==18?196:q==21?220:q==22?164:q==17?148:q==10?168:q==11?220:0;}
template<bool inverse> __global__ void layout24(const unsigned* src,unsigned* dst,int pairs,int rows,int words){
 int i=blockIdx.x*256+threadIdx.x;
 int pitch=(words+3)&~3,span=inverse?words:pitch;
 if(i>=rows*pairs*span)return;
 int r=i/span/pairs,p=i/span%pairs,j=i%span;
 int a=(r*pairs+p)*words+j,b=(p*rows+r)*pitch+j;
 if(inverse)dst[a]=src[b];else dst[b]=j<words?src[a]:0;
}
__global__ void equal24(const unsigned* a,const unsigned* b,int words,int* bad){
 int i=blockIdx.x*256+threadIdx.x;
 if(i<words&&a[i]!=b[i])atomicExch(bad,1);
}
