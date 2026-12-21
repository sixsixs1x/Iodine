function textureCases() {
  return Array.from({length: 12}, (_, i) => `
    case ${i}u: {
      let dims = vec2f(textureDimensions(t_tex_${i}));
      let uv = xe_uv_scale_ex(coord.xy, delta.xy, texInfo, dims, unnorm);
      if (!computed) {
        value = textureSampleLevel(t_tex_${i}, t_samp_${i}, uv, max(0.0,bias));
      } else if (bias != 0.0) {
        value = textureSampleBias(t_tex_${i}, t_samp_${i}, uv, bias);
      } else {
        value = textureSample(t_tex_${i}, t_samp_${i}, uv);
      }
    }`).join("");
}

function source(n: number, pixel: boolean, extended: boolean) {
  const shift = 16 - 8*n;
  const temp = ["true", "(c & 0x80000000u)!=0u", "(c >> 30u)==3u"][n];
  return `
    let q${n} = (c >> ${shift}u) & 255u;
    let sw${n} = (b >> ${shift}u) & 255u;
    let neg${n} = (b & (1u << ${26-n}u)) != 0u;
    let rel${n} = (b & select(0x40000000u,0x80000000u,${temp})) != 0u;
    var x${n}: vec4f;
    if ((c & (1u << ${31-n}u)) != 0u${n === 2 ? " && !paired" : ""}) {
      x${n} = r[${extended ? `clamp(i32(q${n} & 31u) + select(0,aL,(q${n}&64u)!=0u),0,31)` : `q${n} & 31u`}];
      if ((q${n} & 128u)!=0u) { x${n} = abs(x${n}); }
    } else {
      let idx = clamp(i32(q${n}) + ${extended ? `select(0,select(aL,a0,(b&0x20000000u)!=0u),rel${n})` : `select(0,a0,rel${n} && (b & 0x20000000u)!=0u)`},0,255);
      x${n} = ${pixel ? "u_pc" : "u_vc"}.c[idx];
      if ((a & 128u)!=0u) { x${n} = abs(x${n}); }
    }
    x${n} = vec4f(x${n}[sw${n}&3u], x${n}[((sw${n}>>2u)+1u)&3u],
      x${n}[((sw${n}>>4u)+2u)&3u], x${n}[((sw${n}>>6u)+3u)&3u]);
    if (neg${n}) { x${n} = -x${n}; }
  `;
}

const vertexFetch = `
  let attr = inst.w >> 4u;
  let index = r[(attr>>4u)&31u][(attr>>10u)&3u];
  let base = i32(floor(index + select(0.0,0.5,(attr & 4096u)!=0u)));
  value = xe_vfetch(attr & 15u, base*i32(attr>>13u) + extractBits(i32(c),8u,23u),
    (b>>16u)&63u, (b&4096u)!=0u, (b&8192u)==0u, extractBits(i32(b),24u,6u));
`;

function fetch(pixel: boolean, extended: boolean) {
  return `
    if ((b>>31u)!=0u && p0 != ((c>>31u)!=0u)) { continue; }
    var value = vec4f(0.0);
    ${pixel && extended ? `if (kind==6u) {
      let src = r[(a>>5u)&31u];
      let uv = vec2f(src[(a>>26u)&3u],src[(a>>28u)&3u]);
      let dx = dpdx(uv); let dy = dpdy(uv);
      value = vec4f(dx.x,dy.x,dx.y,dy.y);
    }` : ""}
    if (kind==1u) {
      ${pixel ? "" : vertexFetch}
    } else if (kind==2u) {
      let src = r[(a>>5u)&31u];
      let coord = vec3f(src[(a>>26u)&3u],src[(a>>28u)&3u],src[a>>30u]);
      let slot = inst.w >> 4u;
      let texInfo = u_sys.tf_meta[slot + ${pixel ? 0 : 16}u];
      let bias = f32(extractBits(i32(c),2u,7u))/16.0;
      let delta = vec3f(f32(extractBits(i32(c),16u,5u)),f32(extractBits(i32(c),21u,5u)),f32(extractBits(i32(c),26u,5u)))*0.5;
      let unnorm = (a & (1u<<25u))!=0u;
      ${pixel ? `
      let computed = (b & (1u<<28u))!=0u;
      switch slot {
        ${textureCases()}
        case 12u: {
          let dir = xe_cube_dir(coord);
          if (computed) { value = textureSample(t_tex_12,t_samp_12,dir); }
          else { value = textureSampleLevel(t_tex_12,t_samp_12,dir,max(0.0,bias)); }
        }
        default: {
          let dims = vec3f(textureDimensions(t_tex_13));
          let uvw = select(coord,coord/dims,unnorm) + delta/dims;
          if (computed) { value = textureSample(t_tex_13,t_samp_13,uvw); }
          else { value = textureSampleLevel(t_tex_13,t_samp_13,uvw,max(0.0,bias)); }
        }
      }` : `
      let dims = vec2f(textureDimensions(t_tex_0));
      let uv = vec2f(coord.x,0.5);
      value = textureSampleLevel(t_tex_0,t_samp_0,select(uv,uv/dims,unnorm)+delta.xy/dims,max(0.0,bias));`}
      value = xe_tex_post(value,texInfo.x,texInfo.y);
    }
    let dest = (a>>12u)&31u;
    var fetched = r[dest];
    for (var j=0u; j<4u; j++) {
      let sel = (b>>(3u*j))&7u;
      if (sel<4u) { fetched[j]=value[sel]; }
      else if (sel<6u) { fetched[j]=f32(sel-4u); }
    }
    r[dest]=fetched;
    continue;
  `;
}

export function interpreterBody(pixel: boolean, depth: boolean, extended = false) {
  const outputs = Array.from({length: pixel ? 4 : 10}, (_, i) => `
      case ${i}u: { ${pixel ? "oC" : "o"}${i} = select(${pixel ? "oC" : "o"}${i},result,mask); }`).join("");
  return `
  let origin = u_sys.programs.${pixel ? "y" : "x"};
  var ip = 0u;
  ${extended ? "var loopRem = array<u32, 4>(0u,0u,0u,0u); var loopSaved = array<i32, 4>(0,0,0,0); var loopSp = 0u; var clauses=0u;" : ""}
  loop {
    let inst = instructions[origin+ip];
    ip++;
    let a=inst.x; let b=inst.y; let c=inst.z;
    let kind=inst.w&15u;
    if (kind==4u) { break; }
    ${extended ? `
    if (kind==9u) {
      clauses++;
      if (clauses>2048u) { break; }
      continue;
    }
    if (kind==7u || kind==8u) {
      let word=xe_loop_word((b>>16u)&31u);
      if (kind==7u) {
        let cnt=word&255u;
        if (cnt==0u) { ip=a; continue; }
        if (loopSp<4u) {
          loopRem[loopSp]=cnt;
          loopSaved[loopSp]=aL;
          loopSp++;
        }
        if ((b&8192u)==0u) { aL=i32((word>>8u)&255u); }
      } else if (loopSp>0u) {
        let top=loopSp-1u;
        loopRem[top]-=1u;
        aL+=extractBits(i32(word),16u,8u);
        if ((b&(1u<<21u))!=0u && p0==((c&1024u)!=0u)) { loopRem[top]=0u; }
        if (loopRem[top]>0u) { ip=a; } else { loopSp=top; aL=loopSaved[top]; }
      }
      continue;
    }` : ""}
    if (kind==3u) {
      let test = select(xe_bool((c>>2u)&255u),p0,(b&16384u)!=0u);
      if ((b&8192u)!=0u || test==((c&1024u)!=0u)) { ip=a; }
      continue;
    }
    if (kind!=0u) { ${fetch(pixel,extended)} }
    if ((b & (1u<<28u))!=0u && p0 != ((b & (1u<<27u))!=0u)) { continue; }
    let vo=(c>>24u)&31u;
    let so=a>>26u;
    let paired=so>=42u && so<=47u;
    ${source(0,pixel,extended)}
    ${source(1,pixel,extended)}
    ${source(2,pixel,extended)}
    var v=vec4f(0.0);
    switch vo {
      case 0u: { v=x0+x1; }
      case 1u: { v=${pixel ? "x0*x1" : "xe_mul(x0,x1)"}; }
      case 2u: { v=max(x0,x1); }
      case 3u: { v=min(x0,x1); }
      case 4u: { v=select(vec4f(0),vec4f(1),x0==x1); }
      case 5u: { v=select(vec4f(0),vec4f(1),x0>x1); }
      case 6u: { v=select(vec4f(0),vec4f(1),x0>=x1); }
      case 7u: { v=select(vec4f(0),vec4f(1),x0!=x1); }
      case 8u: { v=fract(x0); }
      case 9u: { v=trunc(x0); }
      case 10u: { v=floor(x0); }
      case 11u: { v=${pixel ? "fma(x0,x1,x2)" : "xe_mad(x0,x1,x2)"}; }
      case 12u: { v=select(x2,x1,x0==vec4f(0)); }
      case 13u: { v=select(x2,x1,x0>=vec4f(0)); }
      case 14u: { v=select(x2,x1,x0>vec4f(0)); }
      case 15u: { v=vec4f(${pixel ? "dot(x0,x1)" : "dot(xe_mul(x0,x1),vec4f(1))"}); }
      case 16u: { v=vec4f(${pixel ? "dot(x0.xyz,x1.xyz)" : "dot(xe_mul(x0,x1).xyz,vec3f(1))"}); }
      case 17u: { v=vec4f(${pixel ? "dot(x0.xy,x1.xy)" : "xe_muls(x0.x,x1.x)+xe_muls(x0.y,x1.y)"}+x2.x); }
      case 18u: { v=xe_cube(x0,x1); }
      ${extended ? `
      case 19u: { v=vec4f(max(max(x0.x,x0.y),max(x0.z,x0.w))); }
      case 20u,21u,22u,23u: {
        var cmp=x1==vec4f(0);
        if (vo==21u) { cmp=x1!=vec4f(0); }
        if (vo==22u) { cmp=x1>vec4f(0); }
        if (vo==23u) { cmp=x1>=vec4f(0); }
        p0=x0.w==0.0 && cmp.w;
        v=vec4f(select(x0.x+1.0,0.0,x0.x==0.0 && cmp.x));
      }
      case 24u,26u,27u: {
        var k=any(x0==x1);
        if (vo==26u) { k=any(x0>=x1); }
        if (vo==27u) { k=any(x0!=x1); }
        ${pixel ? "if (k) { discard; }" : ""}
        v=vec4f(select(0.0,1.0,k));
      }
      case 28u: { v=vec4f(1.0,${pixel ? "x0.y*x1.y" : "xe_muls(x0.y,x1.y)"},x0.z,x1.w); }
      case 29u: { a0=i32(clamp(floor(x0.w+0.5),-256.0,255.0)); v=max(x0,x1); }` : ""}
      case 25u: {
        let kill=any(x0>x1);
        ${pixel ? "if (kill) { discard; }" : ""}
        v=vec4f(select(0.0,1.0,kill));
      }
      default: {}
    }
    if ((a & (1u<<24u))!=0u) { v=clamp(v,vec4f(0),vec4f(1)); }
    let sa=x2.w;
    var sb=x2.x;
    if (paired) {
      let t=(so&1u)|((c>>28u)&2u)|(sw2&28u);
      sb=r[t][sw2&3u];
      if (neg2) { sb=-sb; }
    }
    var s=ps;
    switch so {
      case 0u,44u,45u: { s=sa+sb; }
      case 1u: { s=sa+ps; }
      case 2u,42u,43u: { s=${pixel ? "sa*sb" : "xe_muls(sa,sb)"}; }
      case 3u: { s=${pixel ? "sa*ps" : "xe_muls(sa,ps)"}; }
      case 5u: { s=max(sa,sb); }
      case 6u: { s=min(sa,sb); }
      case 8u: { s=select(0.0,1.0,sa>0.0); }
      case 9u: { s=select(0.0,1.0,sa>=0.0); }
      case 10u: { s=select(0.0,1.0,sa!=0.0); }
      case 11u: { s=fract(sa); }
      case 12u: { s=trunc(sa); }
      case 13u: { s=floor(sa); }
      case 14u: { s=exp2(${pixel ? "min(sa,60.0)" : "sa"}); }
      case 16u: { s=log2(max(sa,1e-30)); }
      case 17u: { s=xe_rcpc(sa); }
      case 19u: { s=xe_rcp(sa); }
      case 22u: { s=xe_rsq(sa); }
      case 23u: { a0=i32(clamp(floor(sa+0.5),-256.0,255.0)); s=max(sa,sb); }
      case 25u,46u,47u: { s=sa-sb; }
      ${extended ? `
      case 4u: { s=select(${pixel ? "sa*ps" : "xe_muls(sa,ps)"},-3.402823466e+38,ps<=-3.402823e+38 || sb<=0.0); }
      case 7u: { s=select(0.0,1.0,sa==0.0); }
      case 15u: { s=xe_log2c(sa); }
      case 18u: { s=xe_rcpf(sa); }
      case 20u: { s=xe_rsqc(sa); }
      case 21u: { s=xe_rsqf(sa); }
      case 24u: { a0=i32(clamp(floor(sa),-256.0,255.0)); s=max(sa,sb); }
      case 26u: { s=sa-ps; }
      case 35u,36u,37u,38u,39u: {
        var k=sa==0.0;
        if (so==36u) { k=sa>0.0; }
        if (so==37u) { k=sa>=0.0; }
        if (so==38u) { k=sa!=0.0; }
        if (so==39u) { k=sa==1.0; }
        ${pixel ? "if (k) { discard; }" : ""}
        s=select(0.0,1.0,k);
      }
      case 30u: { p0=sa>=0.0; s=select(1.0,0.0,p0); }
      case 31u: { p0=sa==1.0; s=select(select(sa,1.0,sa==0.0),0.0,p0); }
      case 32u: { p0=sa<=1.0; s=select(sa-1.0,0.0,p0); }
      case 33u: { p0=false; s=3.402823466e+38; }
      case 34u: { p0=sa==0.0; s=select(sa,0.0,p0); }` : ""}
      case 27u,28u,29u: {
        p0=select(select(sa==0.0,sa!=0.0,so==28u),sa>0.0,so==29u);
        s=select(1.0,0.0,p0);
      }
      case 40u: { s=sqrt(max(sa,0.0)); }
      case 48u: { s=sin(sa); }
      case 49u: { s=cos(sa); }
      default: {}
    }
    if ((a & (1u<<25u))!=0u) { s=clamp(s,0.0,1.0); }
    if (so!=50u) { ps=s; }
    let lanes=vec4u(1u,2u,4u,8u);
    let vm=(vec4u(a>>16u)&lanes)!=vec4u(0);
    let sm=(vec4u(a>>20u)&lanes)!=vec4u(0);
    let vd=a&63u;
    let sd=(a>>8u)&31u;
    if ((a&32768u)==0u) {
      ${extended ? `
      let vr=clamp(i32(vd)+select(0,aL,(a&64u)!=0u),0,31);
      let sr=clamp(i32(sd)+select(0,aL,(a&16384u)!=0u),0,31);
      if (any(vm)) { r[vr]=select(r[vr],v,vm); }
      if (any(sm)) { r[sr]=select(r[sr],vec4f(s),sm); }` : `
      if (any(vm)) { r[vd]=select(r[vd],v,vm); }
      if (any(sm)) { r[sd]=select(r[sd],vec4f(s),sm); }`}
    } else {
      let mask=vm|sm|vec4<bool>((a&16384u)!=0u);
      let result=select(select(select(vec4f(0),v,vm),vec4f(s),sm),vec4f(1),vm&sm);
      switch vd {
        ${outputs}
        ${pixel ? (depth ? "case 61u: { if (mask.x) { oDepth=result.x; } }" : "") :
        "case 62u: { oPos=select(oPos,result,mask); }"}
        default: {}
      }
    }
  }
  `;
}
