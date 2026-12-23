"""Path-trace the Fe6Co2Ge crystal for the README, using WebGL in headless Chrome.

The lattice is the GNoME structure in validation/fe6co2ge_qe. Arrows are illustrative: they show parallel
(ferromagnetic) moments, not a calculated direction. Standard library only; needs Chrome and a GPU.

Usage:   python scripts/figures/readme/crystal.py [--preview]
Outputs: docs/assets/hero-light.webp, docs/assets/hero-dark.webp
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

from structure import BOND_CUTOFF, OUT, ROOT, cartesian, find_chrome, read_atoms

ATOM_RADIUS = {"Fe": 0.60, "Co": 0.57, "Ge": 0.64}
SPIN = (0.52, -0.18, 0.835)  # shared arrow direction, illustrative

# Linear-light colours. "key" and "fill" are studio lights, "top" and "low" the surrounding dome.
THEMES = {
    "light": {
        "Fe": (0.020, 0.115, 0.80), "Co": (0.22, 0.12, 0.86), "Ge": (0.80, 0.84, 0.92),
        "bond": (0.62, 0.70, 0.84), "arrow": (1.0, 0.20, 0.075),
        "top": (0.98, 1.02, 1.10), "low": (0.62, 0.70, 0.95), "key": (3.4, 3.2, 3.0), "fill": (0.5, 0.8, 1.7),
        "bgA": (1.0, 1.0, 1.0), "bgB": (0.62, 0.80, 1.0), "bgC": (0.80, 0.74, 1.0), "fog": 0.80,
    },
    "dark": {
        "Fe": (0.025, 0.14, 0.95), "Co": (0.30, 0.17, 0.95), "Ge": (0.74, 0.80, 0.92),
        "bond": (0.30, 0.38, 0.58), "arrow": (1.0, 0.22, 0.08),
        "top": (0.13, 0.19, 0.42), "low": (0.03, 0.045, 0.13), "key": (4.6, 4.4, 4.4), "fill": (0.35, 0.9, 2.8),
        "bgA": (0.00402, 0.00560, 0.00857), "bgB": (0.012, 0.055, 0.24), "bgC": (0.055, 0.025, 0.18), "fog": 0.82,
    },
}

SHADER = r"""#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D prims, prev; uniform int groups, frame; uniform vec2 res;
uniform vec3 eye, target; uniform float fov, aperture, focus, fogNear, fogFar, fogMax;
uniform vec3 top, low, key, fill;
out vec4 color;
uint s;
float rnd(){ s = s*747796405u+2891336453u; uint w=((s>>((s>>28u)+4u))^s)*277803737u; w=(w>>22u)^w; return float(w)/4294967296.0; }
vec3 cosine(vec3 n){ float a=6.2831853*rnd(), z=2.0*rnd()-1.0; return normalize(n+sqrt(max(0.,1.-z*z))*vec3(cos(a),sin(a),0.)+vec3(0,0,z)); }
float sphere(vec3 o, vec3 d, vec3 c, float r){ vec3 p=o-c; float b=dot(p,d), h=b*b-dot(p,p)+r*r; if(h<0.) return -1.; h=sqrt(h); return -b-h>1e-3?-b-h:-1.; }
float capsule(vec3 o, vec3 d, vec3 a, vec3 b, float r){
  vec3 ba=b-a, oa=o-a; float bb=dot(ba,ba), bd=dot(ba,d), bo=dot(ba,oa), rd=dot(d,oa), oo=dot(oa,oa);
  float A=bb-bd*bd, B=bb*rd-bo*bd, C=bb*oo-bo*bo-r*r*bb, h=B*B-A*C;
  if(h<0.) return -1.; float t=(-B-sqrt(h))/A, y=bo+t*bd;
  if(y>0.&&y<bb) return t>1e-3?t:-1.;
  return sphere(o,d,y<=0.?a:b,r); }
float cone(vec3 o, vec3 d, vec3 a, vec3 b, float r, out vec3 n){
  vec3 ba=b-a, oa=o-a; float L=length(ba); vec3 w=ba/L; float k=r/L;
  float dw=dot(d,w), ow=dot(oa,w); float q=L-ow; vec3 dp=d-dw*w, op=oa-ow*w; float best=-1.;
  float A=dot(dp,dp)-k*k*dw*dw, B=dot(dp,op)+k*k*q*dw, C=dot(op,op)-k*k*q*q, h=B*B-A*C;
  if(h>0.&&abs(A)>1e-7){ h=sqrt(h); for(int i=0;i<2;i++){ float t=(-B+(i==0?-h:h))/A, y=ow+t*dw;
      if(t>1e-3&&y>0.&&y<L&&(best<0.||t<best)){ best=t; n=normalize(normalize(op+t*dp)+k*w); } } }
  if(abs(dw)>1e-6){ float t=-ow/dw; vec3 p=oa+t*d; if(t>1e-3&&dot(p,p)<r*r&&(best<0.||t<best)){ best=t; n=-w; } }
  return best; }
float hit(vec3 o, vec3 d, out vec3 n, out vec3 alb){
  float best=1e9; int id=-1; vec3 cn; 
  for(int j=0;j<groups;j++){
   vec4 ball=texelFetch(prims,ivec2(3,j),0); vec3 q=o-ball.xyz; float qb=dot(q,d), qc=dot(q,q)-ball.w*ball.w, qh=qb*qb-qc;
   if(qh<0.||(qc>0.&&(qb>0.||-qb-sqrt(qh)>best))) continue;
   ivec2 span=ivec2(texelFetch(prims,ivec2(4,j),0).xy);
   for(int i=span.x;i<span.y;i++){
    vec4 a=texelFetch(prims,ivec2(0,i),0), b=texelFetch(prims,ivec2(1,i),0); float t; vec3 m;
    if(b.w<.5) t=sphere(o,d,a.xyz,a.w); else if(b.w<1.5) t=capsule(o,d,a.xyz,b.xyz,a.w); else t=cone(o,d,a.xyz,b.xyz,a.w,m);
    if(t>0.&&t<best){ best=t; id=i; cn=m; } } }
  if(id<0) return -1.;
  vec4 a=texelFetch(prims,ivec2(0,id),0), b=texelFetch(prims,ivec2(1,id),0); alb=texelFetch(prims,ivec2(2,id),0).rgb;
  vec3 p=o+best*d;
  if(b.w<.5) n=(p-a.xyz)/a.w; else if(b.w<1.5){ vec3 ba=b.xyz-a.xyz; n=normalize(p-a.xyz-clamp(dot(p-a.xyz,ba)/dot(ba,ba),0.,1.)*ba); } else n=cn;
  return best; }
vec3 F,R,U;
vec3 env(vec3 d){
  vec3 c=mix(low,top,smoothstep(-.7,.8,d.z));
  vec3 k=normalize(-F*.55-R*.62+U*.95), f=normalize(F*.45+R*.95+U*.15);
  c+=key*smoothstep(.80,.93,dot(d,k)); c+=fill*smoothstep(.45,.95,dot(d,f)); return c; }
void main(){
  s=uint(gl_FragCoord.x)*1973u+uint(gl_FragCoord.y)*9277u+uint(frame)*26699u+1u; rnd(); rnd();
  F=normalize(target-eye); R=normalize(cross(F,vec3(0,0,1))); U=cross(R,F);
  vec2 uv=gl_FragCoord.xy/res, px=(gl_FragCoord.xy+vec2(rnd(),rnd())-.5-res*.5)/res.y*2.*tan(fov*.5);
  vec3 dir=normalize(F+px.x*R+px.y*U), fp=eye+dir*(focus/dot(dir,F));
  float ang=6.2831853*rnd(), rad=aperture*sqrt(rnd());
  vec3 o=eye+(R*cos(ang)+U*sin(ang))*rad, d=normalize(fp-o), thr=vec3(1), L=vec3(0);
  float fog=0., alpha=1.;
  for(int b=0;b<5;b++){
    vec3 n,alb; float t=hit(o,d,n,alb);
    if(t<0.){ if(b==0) alpha=0.; else L+=thr*env(d); break; }
    if(b==0) fog=fogMax*smoothstep(fogNear,fogFar,t);
    o+=t*d+n*2e-3; float c=max(0.,dot(-d,n)), fr=.045+.955*pow(1.-c,5.);
    if(rnd()<fr) d=normalize(reflect(d,n)+.10*(cosine(n)-n)); else { thr*=alb; d=cosine(n); }
    if(dot(d,n)<=0.) d=reflect(d,n);
  }
  alpha*=1.-fog; color=texelFetch(prev,ivec2(gl_FragCoord.xy),0)+vec4(min(L,vec3(12.))*alpha,alpha); }"""

SHOW = r"""#version 300 es
precision highp float; uniform highp sampler2D prev; uniform float spp, cutout; uniform vec2 res; uniform vec3 bgA, bgB, bgC; out vec4 color;
vec3 tone(vec3 x){ vec3 k=max(x-.70,0.); return min(x,.70)+.30*k/(k+.42); }
vec3 backdrop(vec2 p){
  vec2 q=abs(p-.5)*2.; float edge=(1.-smoothstep(.45,1.,q.x))*(1.-smoothstep(.35,1.,q.y));
  vec2 u=(p-vec2(.63,.42))*vec2(3.9,2.7), w=(p-vec2(.33,.58))*vec2(4.6,2.9); float g1=exp(-dot(u,u)), g2=exp(-dot(w,w));
  return mix(mix(bgA,bgB,g1*edge),bgC,.75*g2*edge); }
void main(){ vec4 v=texelFetch(prev,ivec2(gl_FragCoord.xy),0)/spp; float a=cutout>.5?v.a:1.;
  vec3 c=v.a>0.?tone(v.rgb/v.a):vec3(0); if(cutout<.5) c=mix(backdrop(gl_FragCoord.xy/res),c,v.a);
  c=mix(c*12.92,1.055*pow(c,vec3(1./2.4))-.055,step(.0031308,c)); c+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5)/255.; color=vec4(c*a,a); }"""

PAGE = r"""<!doctype html><body><script>
const S=__SCENE__, c=document.createElement('canvas'); c.width=S.w; c.height=S.h;
const g=c.getContext('webgl2',{preserveDrawingBuffer:true,premultipliedAlpha:true,antialias:false});
let msg='';
try{
 if(!g||!g.getExtension('EXT_color_buffer_float')) throw 'WebGL2 float targets unavailable';
 const prog=f=>{const p=g.createProgram();for(const [t,s] of [[g.VERTEX_SHADER,`#version 300 es
 void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}`],[g.FRAGMENT_SHADER,f]]){
  const h=g.createShader(t);g.shaderSource(h,s);g.compileShader(h);if(!g.getShaderParameter(h,g.COMPILE_STATUS))throw g.getShaderInfoLog(h);g.attachShader(p,h);}
  g.linkProgram(p);if(!g.getProgramParameter(p,g.LINK_STATUS))throw g.getProgramInfoLog(p);return p;};
 const tex=(w,h,d)=>{const t=g.createTexture();g.bindTexture(g.TEXTURE_2D,t);g.texImage2D(g.TEXTURE_2D,0,g.RGBA32F,w,h,0,g.RGBA,g.FLOAT,d);
  g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MIN_FILTER,g.NEAREST);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MAG_FILTER,g.NEAREST);return t;};
 const P=prog(S.shader),Q=prog(S.show),prims=tex(5,S.count,new Float32Array(S.prims));
 const buf=[0,1].map(()=>{const t=tex(S.w,S.h,null),f=g.createFramebuffer();g.bindFramebuffer(g.FRAMEBUFFER,f);
  g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,t,0);return{t,f};});
 const set=(p,u)=>{for(const k in u){const l=g.getUniformLocation(p,k),v=u[k];if(!l)continue;Array.isArray(v)?g['uniform'+v.length+'fv'](l,v):g.uniform1f(l,v);}};
 g.viewport(0,0,S.w,S.h);g.bindVertexArray(g.createVertexArray());
 g.useProgram(P);set(P,S.uniforms);g.uniform1i(g.getUniformLocation(P,'prims'),0);g.uniform1i(g.getUniformLocation(P,'prev'),1);
 g.uniform1i(g.getUniformLocation(P,'groups'),S.groups);g.activeTexture(g.TEXTURE0);g.bindTexture(g.TEXTURE_2D,prims);
 const one=new Float32Array(4);g.enable(g.SCISSOR_TEST);
 for(let i=0;i<S.spp;i++){g.uniform1i(g.getUniformLocation(P,'frame'),i);g.activeTexture(g.TEXTURE1);g.bindTexture(g.TEXTURE_2D,buf[i%2].t);
  g.bindFramebuffer(g.FRAMEBUFFER,buf[1-i%2].f);
  for(let y=0;y<S.h;y+=250){g.scissor(0,y,S.w,250);g.drawArrays(g.TRIANGLES,0,3);g.readPixels(0,y,1,1,g.RGBA,g.FLOAT,one);}}
 g.disable(g.SCISSOR_TEST);g.bindFramebuffer(g.FRAMEBUFFER,null);g.useProgram(Q);set(Q,{...S.uniforms,spp:S.spp});
 g.activeTexture(g.TEXTURE1);g.bindTexture(g.TEXTURE_2D,buf[S.spp%2].t);g.uniform1i(g.getUniformLocation(Q,'prev'),1);g.drawArrays(g.TRIANGLES,0,3);
 msg=c.toDataURL(S.format,.93);
}catch(e){msg='ERROR '+e;}
document.body.innerHTML='<pre id="out"></pre>';document.getElementById('out').textContent=msg;
</script></body>"""


def add(a, b, scale=1.0):
    return tuple(x + scale * y for x, y in zip(a, b))


def build_prims(theme: dict, repeat: tuple[range, range, range], *, spins: bool, closed: bool, keep) -> dict:
    """Spheres, bonds and arrows as RGBA texels: (a, radius), (b, type), colour, then per-atom bounding groups."""
    sites = []
    for element, fx, fy, fz in read_atoms():
        for i in repeat[0]:
            for j in repeat[1]:
                for k in repeat[2]:
                    x, y, z = fx + i, fy + j, fz + k
                    if closed and not (x <= 1.001 and y <= 1.001 and -0.01 <= z <= 1.001):
                        continue
                    p = cartesian(x, y, z)
                    if keep(p):
                        sites.append((element, p))
    shapes: list[tuple[float, ...]] = []
    groups: list[tuple[float, ...]] = []

    def emit(a, radius, b, kind, colour):
        shapes.append((*a, radius, *b, kind, *colour, 1.0))

    for index, (element, p) in enumerate(sites):
        start = len(shapes)
        emit(p, ATOM_RADIUS[element] * (0.95 if spins else 1.0), p, 0, theme[element])
        for _, q in sites[index + 1:]:
            if math.dist(p, q) < BOND_CUTOFF:
                emit(p, 0.085 if spins else 0.115, q, 1, theme["bond"])
        if spins and element != "Ge":
            emit(add(p, SPIN, -0.98), 0.115, add(p, SPIN, 0.90), 1, theme["arrow"])
            emit(add(p, SPIN, 0.84), 0.30, add(p, SPIN, 1.50), 2, theme["arrow"])
        reach = max([1.6 if spins else 0.7] + [math.dist(s[:3], s[4:7]) + 0.12 for s in shapes[start:] if s[7] == 1])
        groups.append((*p, reach, start, len(shapes), 0.0, 0.0))
    rows = [shape + (groups[i] if i < len(groups) else (0.0,) * 8) for i, shape in enumerate(shapes)]
    return {"prims": [v for row in rows for v in row], "count": len(rows), "groups": len(groups)}


def render(theme: dict, shapes: dict, camera: dict, size: tuple[int, int], spp: int, fmt: str) -> bytes:
    """Return the encoded image. fmt is a MIME type."""
    uniforms = {k: list(theme[k]) for k in ("top", "low", "key", "fill", "bgA", "bgB", "bgC")}
    uniforms |= camera | {"res": list(size)}
    scene = {"w": size[0], "h": size[1], "spp": spp, "format": fmt, **shapes,
             "shader": SHADER, "show": SHOW, "uniforms": uniforms}
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "scene.html"
        html.write_text(PAGE.replace("__SCENE__", json.dumps(scene)), encoding="utf-8")
        result = subprocess.run(
            [find_chrome(), "--headless=new", "--use-angle=metal" if Path("/System/Library").exists() else "--use-gl=angle",
             "--ignore-gpu-blocklist", f"--user-data-dir={tmp}/profile", "--dump-dom", html.as_uri()],
            capture_output=True, text=True, timeout=400)
    match = re.search(r"data:image/\w+;base64,([A-Za-z0-9+/=]+)", result.stdout)
    if not match:
        raise SystemExit(f"Render failed: {result.stdout[-600:] or result.stderr[-600:]}")
    return base64.b64decode(match.group(1))


def render_cell(theme_name: str, pixels: int = 760, spp: int = 600) -> bytes:
    """One unit cell on a transparent background, as PNG. Used by overview.py."""
    theme, middle, distance = THEMES[theme_name], cartesian(0.5, 0.5, 0.5), 60.0
    spin, tilt = math.radians(-73), math.radians(13)
    eye = add(middle, (math.cos(tilt) * math.cos(spin), math.cos(tilt) * math.sin(spin), math.sin(tilt)), distance)
    camera = {"eye": list(eye), "target": list(middle), "fov": 2 * math.atan(5.0 / distance), "aperture": 0.0,
              "focus": distance, "fogNear": 0, "fogFar": 1, "fogMax": 0, "cutout": 1}
    shapes = build_prims(theme, (range(2), range(2), range(-1, 1)), spins=False, closed=True, keep=lambda p: True)
    return render(theme, shapes, camera, (pixels, pixels), spp, "image/png")


def render_hero(theme_name: str, preview: bool = False) -> bytes:
    """A floating slab, one cell thick, with a vertical edge towards the camera."""
    theme = THEMES[theme_name]
    camera = {"eye": [-9.9, -28.4, 13.6], "target": [6.2, 3.6, 3.35], "fov": math.radians(21), "aperture": 0.62,
              "focus": 31.5, "fogNear": 30.5, "fogFar": 54.0, "fogMax": theme["fog"], "cutout": 0}
    shapes = build_prims(theme, (range(-1, 9), range(-1, 5), range(-1, 3)), spins=True, closed=False,
                         keep=lambda p: -0.5 < p[0] < 17 and -0.5 < p[1] < 11 and -0.5 < p[2] < 7.6)
    size, spp = ((1200, 480), 30) if preview else ((2400, 960), 700)
    return render(theme, shapes, camera, size, spp, "image/webp")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true", help="half size, few samples")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in THEMES:
        path = OUT / f"hero-{name}.webp"
        path.write_bytes(render_hero(name, args.preview))
        print(f"wrote {path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
