import fs from "node:fs/promises";
import path from "node:path";
import {Workbook, SpreadsheetFile} from "@oai/artifact-tool";

const data=JSON.parse(await fs.readFile(process.argv[2],"utf8"));
const output=path.resolve(process.argv[3]);
const previewDir=path.join(path.dirname(output),"verification","workbook_previews");
const book=Workbook.create();
const ranges=[];
const pct="0.00%",dec="0.00000", sci="0.000E+00";
const key=[["case","案例",148],["seed","种子",86],["scheme","先验",165],["model","模型",74]];
const num=(k,label,format=dec,width=112)=>[k,label,width,format];
const col=(i)=>i<26?String.fromCharCode(65+i):col(Math.floor(i/26)-1)+col(i%26);

function sheet(name,title,note,columns,rows){
  const sh=book.worksheets.add(name);
  const end=col(columns.length),last=6+Math.max(rows.length,1);
  sh.showGridLines=false;
  sh.getRange("B2:"+end+last).format.font={name:"Helvetica Neue",size:10,color:"#233B50"};
  sh.getRange("B2:"+end+last).format.verticalAlignment="center";
  sh.getRange("A1:A7").format.columnWidth=2.83203125;
  sh.getRange("A2").values=[["x"]];
  sh.getRange("A2").format.font={name:"Helvetica Neue",size:10,color:"#AFC5D2"};
  sh.getRange("B2").values=[[title]];
  sh.getRange("B2").format.font={name:"Helvetica Neue",size:14,bold:true,color:"#233B50"};
  sh.getRange("B2:"+end+"2").format.borders={bottom:{style:"thin",color:"#AFC5D2"}};
  sh.getRange("B3").values=[[name]];
  sh.getRange("B5").values=[[note]];
  sh.getRange("B5").format.font.italic=true;
  const field=sh.getRange("B6:"+end+"6");
  field.values=[columns.map(c=>c[1])];
  field.format.fill="#F2F2F2";
  field.format.horizontalAlignment="center";
  field.format.font.bold=true;
  field.format.rowHeight=14;
  if(rows.length){
    sh.getRange("B7:"+end+last).values=rows.map(r=>columns.map(([k])=>(typeof k==="function"?k(r):r[k])??null));
    sh.getRange("B7:"+end+last).format.rowHeight=14;
  }
  for(const [i,[k,label,width,format]] of columns.entries()){
    const c=col(i+1);
    sh.getRange(c+"2:"+c+last).format.columnWidthPx=width;
    if(format){
      const values=sh.getRange(c+"7:"+c+last);
      values.setNumberFormat(format);
      values.format.horizontalAlignment="right";
    } else if(k==="seed"||k==="verdict"||k==="flag"||k==="status"){
      sh.getRange(c+"7:"+c+last).format.horizontalAlignment="center";
    }
  }
  if(rows.length>18) sh.freezePanes.freezeRows(6);
  ranges.push({name,end,last});
  return sh;
}

sheet("种子对照","五案例跨种子模型选择","概率总变差为五模型概率差的绝对值之和的一半。",[
  key[0],key[2],["winner0","930000 首位",116],["winner1","930001 首位",116],num("tv","概率总变差",sci,130)
],data.seeds);

const identity=(r)=>[r.case,r.seed,r.model,r.scheme].join("/");
const positions=new Map(data.scores.map((r,i)=>[identity(r),i+7]));
const paired=data.scores.filter(r=>r.scheme==="P0_CALIBRATED_V22"&&positions.has(identity({...r,scheme:"P0_V21"})));
const diff=sheet("证据差值","相同案例与种子下的先验差异","V2.2 减 V2.1，各先验对应不同的证据积分。",[
  key[0],key[1],key[3],num(null,"V2.1 logZ"),num(null,"V2.2 logZ"),num(null,"logZ 差值"),
  num(null,"V2.1 模型概率",sci),num(null,"V2.2 模型概率",sci),num(null,"概率差值",sci)
],paired);
sheet("独立积分","New Vaal P10 的条件证据复核","参考充分收敛后使用 0.3 个 log 单位作为固定误差标准。",[
  key[3],key[1],num("ref","独立 logZ"),num("spread","参考极差或阶差",sci,146),
  num("seconds","参考秒数","0.0",105),
  num("smc","SMC logZ"),num("error","绝对误差"),num("chain_span","群体 logZ 极差",dec,124),
  ["verdict","精度判定",123]
],data.references);
sheet("正式运行","V2.2 正式运行与采样风险","工程完成状态和独立积分准确性分别记录。",[
  ...key.slice(0,2),num("n","观测点","0",75),["status","工程状态",192],["quality","采样诊断",237],
  ["winner","首位模型",108],num("seconds","采样秒数","0.0",116)
],data.states);
const evidence=sheet("证据明细","逐模型条件证据与概率","Bootstrap 为 2048 次独立群体证据重抽。",[
  ...key,num("logZ","条件 logZ"),num("logZ_range","群体 logZ 极差",dec,126),num("rse","相对标准误",pct),
  num("prob","模型概率",sci),num("ci_lo","Bootstrap 下界",sci),num("ci_hi","Bootstrap 上界",sci),
  num("winner_freq","Bootstrap 胜出",pct),num("seconds","目标秒数","0.0"),
  ["warn","采样警告",440]
],data.scores);
if(data.scores.length){
  evidence.getRange("N7:N"+(data.scores.length+6)).format.wrapText=true;
  for(const [i,row] of data.scores.entries()){
    if(row.warn.length>60) evidence.getRange("B"+(i+7)+":N"+(i+7)).format.rowHeight=14*Math.ceil(row.warn.length/58);
  }
}
for(const [i,r] of paired.entries()){
  const a=positions.get(identity({...r,scheme:"P0_V21"})),b=positions.get(identity(r)),n=i+7;
  diff.getRange("E"+n+":J"+n).formulas=[["='证据明细'!F"+a,"='证据明细'!F"+b,"=F"+n+"-E"+n,
                                      "='证据明细'!I"+a,"='证据明细'!I"+b,"=I"+n+"-H"+n]];
}
sheet("群体与失稳时间","独立群体证据及失稳时间","所有时间坐标均以天表示。HDI 列为剩余失稳时间。",[
  ...key,...[1,2,3,4].map(i=>num("chain"+i,"群体 "+i+" logZ")),
  num("tf_rel_median","相对时刻中位数",dec,136),num("tf_original_median","原始时刻中位数",dec,137),
  num("lead_mean","剩余均值"),num("lead_median","剩余中位数"),num("lead_mode","剩余众数"),
  num("lead90_lo","90% HDI 下"),num("lead90_hi","90% HDI 上"),num("lead95_lo","95% HDI 下"),num("lead95_hi","95% HDI 上")
],data.scores);
sheet("先验预测",(data.predictive[0]?.cases??0)+" 条序列的先验预测对照","各案例每模型 25000 粒子。合理末点定义为实际净位移 ±20%。",[
  key[2],key[3],num("cases","序列数","0",78),num("end_covered","95% 末点覆盖",pct,135),
  num("end_within20","合理末点粒子",pct,135),num("median_ratio","末点中位数量级比",sci,148),
  num("curve_cover","全曲线点覆盖",pct,132),num("tiny_end","极小末点粒子",pct,139),
  num("zero_end","零末点粒子",pct,119),num("large_end","超阈值末点粒子",pct,155),
  num("accelerated","末段加速粒子",pct,136),num("nonfinite_fraction","非有限值",sci,113)
],data.predictive);
sheet("后验参数","V2.2 参数后验和派生 B","PLS 的 K 为采样参数，B 由同一粒子的 K、m、tf 恢复。",[
  key[0],key[1],key[3],["parameter","参数",88],["role","角色",91],num("mean","均值",sci),
  num("median","中位数",sci),num("mode","众数",sci),
  num(r=>JSON.parse(r.hdi90)[0][0],"90% HDI 下",sci),
  num(r=>JSON.parse(r.hdi90)[0][1],"90% HDI 上",sci),
  num(r=>JSON.parse(r.hdi95)[0][0],"95% HDI 下",sci),
  num(r=>JSON.parse(r.hdi95)[0][1],"95% HDI 上",sci)
],data.params);
sheet("边界与相关性","先验边界警告与后验质量","普通 LogUniform 边界以对数分位数定义。",[
  key[0],key[1],key[3],["parameter","参数",97],["window","先验窗口",231],
  num("lower","下边界质量",pct),num("upper","上边界质量",pct),["flag","边界警告",97]
],data.boundaries);
sheet("PLS 幅值关系","PLS 幅值与指数的 Spearman 相关","V2.1 由 B 恢复 K，V2.2 由 K 恢复 B。",[
  key[0],key[1],key[2],num("pls_logB_m","log B 与 m"),num("pls_logK_m","log K 与 m"),num("pls_logK_logB","log K 与 log B",dec,134)
],data.scores.filter(r=>r.model==="PLS"));
book.recalculate();
await fs.mkdir(previewDir,{recursive:true});
for(const {name,end,last} of ranges){
  const img=await book.render({sheetName:name,range:"A1:"+end+Math.min(last,12),scale:1,format:"png"});
  await fs.writeFile(path.join(previewDir,name+".png"),new Uint8Array(await img.arrayBuffer()));
}
await fs.writeFile(path.join(previewDir,"ranges.json"),JSON.stringify(ranges));
const keyCheck=await book.inspect({kind:"table",range:"证据差值!B6:J10",include:"values,formulas",tableMaxRows:5,tableMaxCols:9});
console.log(keyCheck.ndjson);
await (await SpreadsheetFile.exportXlsx(book)).save(output);
