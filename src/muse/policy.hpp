#pragma once
#include <cmath>
#include <algorithm>
struct Policy {
 int depth=7, warm=0, cooldown=0, trials=0, samples=0, tokens=0;
 double ordinary=0, cost=0;
 bool disabled=false;
 int choose(int room)const{
  return disabled||warm<5||cooldown||room<2?0:std::min(depth,room-1);
 }
 void observe(int d,int accepted,int emitted,double ms){
  if(!std::isfinite(ms)||ms<=0||emitted<1){disabled=true;return;}
  if(!d){
   if(warm==0)ordinary=ms;
   else ordinary+=0.25*(ms-ordinary);
   if(warm<5)++warm;
   if(cooldown)--cooldown;
   return;
  }
  if(accepted*4<=d)depth=depth==15?7:3;
  else if(accepted*4>=3*d)depth=depth==3?7:15;
  cost+=ms;tokens+=emitted;
  if(++samples<2)return;
  if(cost>ordinary*tokens){
   depth=3;
   if(trials++)disabled=true;
   else cooldown=32;
  }
  samples=tokens=0;cost=0;
 }
};
#ifdef __CUDACC__
#define BOTH __host__ __device__
#else
#define BOTH
#endif
BOTH inline bool terminal(int x){return x==200001||x==200008;}
struct Decision {int accepted,emitted,ids[16];};
BOTH inline Decision decide(const int* draft,const int* target,int d){
 Decision r{};
 for(int i=0;i<=d;i++){
  int t=target[i];r.ids[r.emitted++]=t;
  if(i==d||t!=draft[i])break;
  ++r.accepted;
  if(terminal(t))break;
 }
 return r;
}

