// Exercise all dashboard selections in Node with a minimal DOM and canvas.
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict')
const page=fs.readFileSync('NR-ChannelLab.html','utf8')
let blocks=0, colors=new Set()
const ctx={fillRect(){blocks++;assert(!this.fillStyle.includes('NaN'));colors.add(this.fillStyle)}}
const fields={speed:{value:'350'},count:{value:'4'},db:{value:'20'},heat:{getContext(){return ctx}}}
const document={getElementById(k){return fields[k]??={}}}
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],{document})
assert.match(fields.compare.textContent,/-7.25/)
assert.match(fields.hold.innerHTML,/3.232%/)
for(const speed of ['3','120','350'])for(const n of ['1','2','4'])for(const db of ['0','10','20','30']){
  fields.speed.value=speed;fields.count.value=n;fields.db.value=db
  for(const method of ['LS','static','LMMSE','bank','Q8','Q12','Q16']){
    fields.method.value=method
    blocks=0;colors.clear();document.onchange()
    assert.equal(blocks,1008);assert(colors.size>5)
    assert.equal(fields.rows.innerHTML.split('<tr').length,9)
    assert(!fields.rows.innerHTML.includes('NaN'))
  }
}
console.log('36 conditions x 7 maps verified')
