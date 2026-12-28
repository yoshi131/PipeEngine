#pragma once
#include <chrono>
#include <vector>
#include <stdexcept>
struct Span {int block,rows,layer,op; double ms;};
struct Meter{
 using Clock=std::chrono::steady_clock;
 std::vector<Span> data;
 int target=-1,block=-1,n=0;
 bool active=false;
 Clock::time_point last;
 void begin(int b,int rows){
  block=b;n=rows;active=target==-2||target==b;
  if(active){data.reserve(data.size()+600);barrier();last=Clock::now();}
 }
 void end(int op,int l=-1){
  if(!active)return;
  barrier();auto now=Clock::now();
  data.push_back({block,n,l,op,std::chrono::duration<double,std::milli>(now-last).count()});
  last=Clock::now();
 }
};
