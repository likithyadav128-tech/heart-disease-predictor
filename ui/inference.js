// Dedicated worker: the only network request loads the public model parameters.
let modelData;
async function loadModels() {
  if (!modelData) {
    const response = await fetch("./models-v1.json");
    if (!response.ok) throw Error("Cannot load models-v1.json. Deploy the complete ui folder.");
    modelData = await response.json();
  }
  return modelData;
}

function encode(d, values) {
  const row = {};
  for (const [i, key] of d.fields.entries()) {
    const raw = String(values[i] ?? "").trim();
    if (d.categories[key]) {
      if (!d.categories[key].includes(raw)) throw Error("Invalid " + key);
      row[key + "_" + raw] = 1;
    } else {
      const [min,max] = d.limits[key], v = Number(raw);
      if (!raw || !Number.isFinite(v) || v < min || v > max ||
          (key !== "Oldpeak" && !Number.isInteger(v))) throw Error("Invalid " + key);
      row[key] = v;
    }
  }
  return d.columns.map((key,i) => i < d.mean.length
    ? (row[key] - d.mean[i]) / d.scale[i] : row[key] ?? 0);
}

function leaf(tree, x) {
  let node = tree[0];
  while (Array.isArray(node)) {
    node = tree[Math.fround(x[node[0]]) <= node[1] ? node[2] : node[3]];
  }
  return node;
}
function nearest(d, x) {
  const distances = d.x.map((row,i) => {
    let sum = 0;
    for (let j=0; j<x.length; j++) sum += (x[j]-row[j])**2;
    return [Math.sqrt(sum), d.y[i]];
  });
  distances.sort((a,b)=>a[0]-b[0]);
  let total=0, positive=0;
  for (let i=0; i<d.k; i++) {
    const [distance,label] = distances[i];
    const w = distances[0][0] === 0 ? Number(distance === 0) : 1/distance;
    total += w;
    positive += label*w;
  }
  return positive/total;
}
function probability(d, name, x) {
  const sigmoid = z => 1/(1+Math.exp(-z));
  const forest = trees => trees.reduce((sum,t)=>sum+leaf(t,x),0)/trees.length;
  const boost = () => sigmoid(d.gb.reduce((sum,t)=>sum+d.rate*leaf(t,x),d.initial));
  switch(name) {
    case "Logistic Regression": return sigmoid(d.coef.reduce((sum,c,i)=>sum+c*x[i],d.intercept));
    case "Random Forest": return forest(d.rf);
    case "Gradient Boosting": return boost();
    case "Extra Trees": return forest(d.et);
    case "KNN": return nearest(d,x);
    case "Voting Ensemble": {
      const [a,b,c] = d.weights;
      return (a*boost()+b*forest(d.et)+c*nearest(d,x))/(a+b+c);
    }
    default: throw Error("Select a supported model.");
  }
}

// Sampled Shapley contributions. Change each categorical field as one group.
function explain(d, name, x) {
  const groups = d.fields.map(key=>d.columns.flatMap((col,i)=>
    col===key || col.startsWith(key+"_") ? [i] : []));
  const sums = groups.map(()=>0);
  let state=42;
  const random = ()=>((state=Math.imul(state,1664525)+1013904223>>>0)/4294967296);
  for (let pass=0; pass<12; pass++) {
    const base = d.x[Math.floor(random()*d.x.length)];
    const order = groups.map((_,i)=>i);
    for(let i=order.length-1; i>0; i--) {
      const j=Math.floor(random()*(i+1));
      [order[i],order[j]]=[order[j],order[i]];
    }
    for (const path of [order,order.slice().reverse()]) {
      const current=base.slice();
      let prev=probability(d,name,current);
      for(const i of path) {
        for(const j of groups[i]) current[j]=x[j];
        const next=probability(d,name,current);
        sums[i]+=next-prev;
        prev=next;
      }
    }
  }
  return sums.map((v,i)=>[d.fields[i],Number((v*100/24).toFixed(2))])
    .sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,5);
}
function run(d, {model,kind,data}) {
  const score = values => {
    const x=encode(d,values), p=probability(d,model,x);
    if (!Number.isFinite(p)) throw Error("Unable to calculate a valid model score.");
    const r={high:p>0.5,score:Number((p*100).toFixed(2)),model};
    if(kind==="explain") r.effects=explain(d,model,x);
    return r;
  };
  if(kind==="batch") {
    const lines=data.trim().split(/\r?\n/).filter(s=>s.trim());
    const split=line=>line.split(",").map(v=>v.trim().replace(/^"(.*)"$/,"$1"));
    if(lines.length<2 || lines.length>2001) throw Error("Use 1–2000 rows.");
    const header=split(lines.shift()), indices=d.fields.map(k=>header.indexOf(k));
    if(indices.includes(-1)||new Set(header).size!==header.length) throw Error("Use the CSV template column names.");
    return lines.map((line,i)=>{
      const row=split(line);
      if(row.length!==header.length) throw Error("Check CSV row "+(i+2));
      try {return score(indices.map(j=>row[j]));}
      catch(error){throw Error("Row "+(i+2)+": "+error.message);}
    });
  }
  return score(data);
}
if (typeof module !== "undefined") module.exports={run,probability};
else self.onmessage=async ({data:request})=>{
  try {self.postMessage({id:request.id,result:run(await loadModels(),request)});}
  catch(error){self.postMessage({id:request.id,error:error.message});}
};
