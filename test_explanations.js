const assert=require("node:assert/strict");
const {run}=require("./ui/inference.js");
const d=require("./ui/models-v1.json");
for(const model of ["Voting Ensemble","KNN","Random Forest","Gradient Boosting","Extra Trees","Logistic Regression"]){
 for(const data of [[54,"F","NAP",130,200,0,"Normal",140,"N",0,"Up"],[65,"M","ASY",160,290,1,"LVH",105,"Y",3,"Flat"]]){
 const r=run(d,{model,data,kind:"single"});
 assert.equal(new Set(r.effects.map(e=>e.i)).size,11);
 assert.ok(Math.abs(r.baseline+r.effects.reduce((s,e)=>s+e.value,0)-r.score)<.00501);
 console.log(model,r.score,r.high);
 }}
