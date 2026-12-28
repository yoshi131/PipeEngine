#pragma once
inline int part22(int left){return left<16?left:16;}
inline int tile22(int left){return left<64?left:64;}
inline int prefix22(int common,int n){return (common<n?common:n-1)/64*64;}
inline int reference22(int out,int t){return t>16?16:(out==6656?16:32);}
inline int head22(int rows){return ((rows-1)/16)*16;}
