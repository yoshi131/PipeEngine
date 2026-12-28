inline int tile18(int mode,int left,bool legacy){
 // Keep the final tile narrow for checked_head and best[].
 return mode>=4 && !legacy && left>P18 ? P18 : (left<B?left:B);
}
inline int reuse18(int mode,int same,int n,int prior){
 if(mode<4)return (same<n?same:n-1)/B*B;
 // A narrow tail can become a wide tile after a prompt extension.
 int pos=0;
 while(pos<same && pos<n-1){
  int step=tile18(mode,n-pos,false);
  if(step!=tile18(mode,prior-pos,false)||pos+step>same||pos+step>=n||step<B)break;
  pos+=step;
 }
 return pos;
}
inline bool route18(int mode,bool target,int in,int out,int rows){
 if(target && ((in==H&&out==F)||(in==F&&out==H)))return true;
 return mode>=3 && rows>=4 && out>=4096 && in%512==0;
}
