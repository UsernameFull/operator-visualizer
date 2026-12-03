// Stage-site adapter for the attested A5 smoke test. The IR has logical tiles,
// but physical UB allocation belongs to a later pass.
import {mlirOwnership} from './mlir-ownership.mjs';
export function pto({bytes,path,options}){
 const source=bytes.toString('utf8'), lines=source.split(/\r?\n/),nodes=[];
 const owners=mlirOwnership(source);
 const defs=new Map(),producer=new Map();
 for(let i=0;i<lines.length;i++){
   const owned=owners.bodyLine(options.entry,i+1),line=owned.trim();
   if(!line||line.startsWith('//')||line==='return')continue;
   if(line.startsWith('%')){
     const m=line.match(/^(%\w+)\s*=\s*([\w.]+)/);
     if(!m||!['arith.constant','pto.make_tensor_view','pto.partition_view','pto.alloc_tile'].includes(m[2]))throw Error(path+':'+(i+1)+': unknown definition');
     defs.set(m[1],m[2]);continue
   }
   if(!line.startsWith('pto.'))continue;
   const m=line.match(/^pto\.(tload|tadd|tstore) ins\(([^:]+):/);
   if(!m)throw Error(path+':'+(i+1)+': unsupported PTO operation');
   const location=i+1,inputs=m[2].match(/%\w+/g);let full=line;
   while(!full.includes('outs(')&&i+1<lines.length && owners.owner(i+2,1)===options.entry){
     i++;
     full+=' '+owners.bodyLine(options.entry,i+1).trim();
   }
   const dest=full.match(/outs\((%\w+)/)?.[1];
   if(!dest||![...inputs,dest].every(id=>defs.has(id)))throw Error(path+':'+location+': unresolved operands');
   const stage={tload:'load',tadd:'vadd',tstore:'store'}[m[1]],id='n'+nodes.length;
   const kind=m[1]==='tadd'?'compute':'transfer';
   nodes.push({id,stage,kind,coreType:'vector',line:location,column:owned.indexOf(line)+1,reads:[],writes:[],after:inputs.map(v=>producer.get(v)).filter(Boolean),inputs,output:dest});
   producer.set(dest,id);
 }
 if(!nodes.length)throw Error(path+':1:1: entry not found or empty');
 return {name:options.entry,source,nodes,granularity:'logical PTO stage sites',
   capabilities:{physicalRanges:false,representativeRoutes:false}};
}
