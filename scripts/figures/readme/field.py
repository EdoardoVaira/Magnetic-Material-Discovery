"""Render the README hero: the magnetic field of a dipole, cut open.

Each sheet is an exact flux surface of a point dipole, r = L sin^2(theta), drawn as a thin glowing membrane.
The front half is removed, so the bright edges are the field lines in the cut plane. Standard library only;
needs Chrome and a GPU.

Usage:   python scripts/figures/readme/field.py [--preview]
Output:  docs/assets/hero.webp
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

from structure import OUT, ROOT, find_chrome

SIZE, SAMPLES, CORNER = (2400, 960), 400, 44  # corner radius in pixels, transparent outside

# Lengths are in arbitrary units, colours are linear light.
SCENE = {
    "eye": [0.0, -9.0, 0.01], "target": [0.0, 0.0, -0.06], "fov": math.radians(27.5),
    "axis": [-0.17, -0.40, 1.0], "light": [-0.36, -0.27, -0.89],
    "shells": [0.85, 1.6, 2.65, 4.1, 6.1],
    "aperture": 0.17, "focus": 9.0,  # the cut plane is in focus, the sheets behind it are not
    "power": 1.75, "gain": 1.3, "base": 0.20, "rim": 1.5, "absorb": 0.45,
    "far": [0.002, 0.009, 0.085], "near": [0.012, 0.105, 0.66],
    "dim": [0.02, 0.16, 1.0], "bright": [0.80, 0.93, 1.0],
}

SHADER = r"""#version 300 es
precision highp float; precision highp int;
uniform vec2 res; uniform int frame; uniform highp sampler2D prev;
uniform vec3 eye, target, axis, light, far, near, dim, bright;
uniform float fov, aperture, focus, power, gain, base, rim, absorb, shells[COUNT];
out vec4 color; uint s;
float rnd(){ s=s*747796405u+2891336453u; uint w=((s>>((s>>28u)+4u))^s)*277803737u; w=(w>>22u)^w; return float(w)/4294967296.; }
// Constant on a flux surface, and equal to its equatorial radius.
float flux(vec3 p){ float z=dot(p,axis), r2=dot(p,p); return r2*sqrt(r2)/max(r2-z*z,1e-9); }
vec3 slope(vec3 p){ float z=dot(p,axis), r2=dot(p,p), r=sqrt(r2), q=max(r2-z*z,1e-9);
  return 3.*r*p/q-r2*r*2.*(p-z*axis)/(q*q); }
void main(){
  s=uint(gl_FragCoord.x)*1973u+uint(gl_FragCoord.y)*9277u+uint(frame)*26699u+1u; rnd(); rnd();
  vec3 F=normalize(target-eye), R=normalize(cross(F,vec3(0,0,1))), U=cross(R,F);
  vec3 cut=normalize(-F-dot(-F,axis)*axis);
  vec2 px=(gl_FragCoord.xy+vec2(rnd(),rnd())-.5-res*.5)/res.y*2.*tan(fov*.5);
  vec3 d=normalize(F+px.x*R+px.y*U), fp=eye+d*(focus/dot(d,F));
  float a=6.2831853*rnd(), lens=aperture*sqrt(rnd());
  vec3 o=eye+(R*cos(a)+U*sin(a))*lens; d=normalize(fp-o);
  float middle=dot(-o,d), t=middle-9.+rnd()*.05, before=flux(o+t*d), clear=1.; vec3 light_sum=vec3(0);
  for(int i=0;i<520;i++){
    float next=t+.036*clamp(length(o+t*d)*.55,.06,1.6); if(next>middle+9.) break;
    float after=flux(o+next*d);
    for(int k=0;k<COUNT;k++) if((before-shells[k])*(after-shells[k])<0.){
      float x=t, y=next, fx=before-shells[k];
      for(int j=0;j<14;j++){ float m=.5*(x+y), fm=flux(o+m*d)-shells[k]; if(fm*fx<0.) y=m; else { x=m; fx=fm; } }
      vec3 p=o+.5*(x+y)*d; float depth=dot(p,cut); if(depth>0.) continue;
      vec3 n=normalize(slope(p)); float edge=pow(max(0.,1.-abs(dot(n,d))),power);
      float lit=mix(base,1.,smoothstep(0.,1.,.5+.5*dot(n,light)));
      float w=edge*lit*gain/(1.+.18*float(k))+rim*lit*(exp(-depth*depth/6.4e-5)+.22*exp(-abs(depth)/.10));
      light_sum+=clear*w*mix(dim,bright,smoothstep(0.,1.,w)); clear*=1.-absorb*clamp(edge+.06,0.,1.); }
    t=next; before=after; }
  float g=length((gl_FragCoord.xy/res-vec2(.5,-.05))*vec2(.95,1.));
  color=texelFetch(prev,ivec2(gl_FragCoord.xy),0)+vec4(light_sum+clear*mix(near,far,smoothstep(0.,1.15,g)),1.); }"""

SHOW = r"""#version 300 es
precision highp float; uniform highp sampler2D prev; uniform float samples, corner; uniform vec2 res; out vec4 color;
void main(){
  vec3 c=texelFetch(prev,ivec2(gl_FragCoord.xy),0).rgb/samples, k=max(c-.6,0.); c=min(c,.6)+.4*k/(k+.4);
  c=mix(c*12.92,1.055*pow(c,vec3(1./2.4))-.055,step(.0031308,c));
  c+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5)*1.5/255.;  // dither against banding
  vec2 q=abs(gl_FragCoord.xy-res*.5)-res*.5+corner; float a=clamp(.5-(length(max(q,0.))-corner),0.,1.);
  color=vec4(c*a,a); }"""

PAGE = r"""<!doctype html><body><script>
const S=__SCENE__, c=document.createElement('canvas'); c.width=S.w; c.height=S.h; let msg='';
try{
 const g=c.getContext('webgl2',{preserveDrawingBuffer:true,antialias:false});
 if(!g||!g.getExtension('EXT_color_buffer_float')) throw 'WebGL2 float targets unavailable';
 const prog=f=>{const p=g.createProgram();for(const [t,s] of [[g.VERTEX_SHADER,`#version 300 es
 void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}`],[g.FRAGMENT_SHADER,f]]){
  const h=g.createShader(t);g.shaderSource(h,s);g.compileShader(h);if(!g.getShaderParameter(h,g.COMPILE_STATUS))throw g.getShaderInfoLog(h);g.attachShader(p,h);}
  g.linkProgram(p);if(!g.getProgramParameter(p,g.LINK_STATUS))throw g.getProgramInfoLog(p);return p;};
 const buf=[0,1].map(()=>{const t=g.createTexture(),f=g.createFramebuffer();g.bindTexture(g.TEXTURE_2D,t);
  g.texImage2D(g.TEXTURE_2D,0,g.RGBA32F,S.w,S.h,0,g.RGBA,g.FLOAT,null);
  for(const m of [g.TEXTURE_MIN_FILTER,g.TEXTURE_MAG_FILTER]) g.texParameteri(g.TEXTURE_2D,m,g.NEAREST);
  g.bindFramebuffer(g.FRAMEBUFFER,f);g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,t,0);return{t,f};});
 const set=(p,u)=>{for(const k in u){const l=g.getUniformLocation(p,k),v=u[k];if(l)k=='shells'?g.uniform1fv(l,v):Array.isArray(v)?g['uniform'+v.length+'fv'](l,v):g.uniform1f(l,v);}};
 const P=prog(S.shader),Q=prog(S.show),one=new Float32Array(4);
 g.viewport(0,0,S.w,S.h);g.bindVertexArray(g.createVertexArray());g.useProgram(P);set(P,S.uniforms);g.enable(g.SCISSOR_TEST);
 for(let i=0;i<S.samples;i++){g.uniform1i(g.getUniformLocation(P,'frame'),i);g.bindTexture(g.TEXTURE_2D,buf[i%2].t);
  g.bindFramebuffer(g.FRAMEBUFFER,buf[1-i%2].f);
  for(let y=0;y<S.h;y+=200){g.scissor(0,y,S.w,200);g.drawArrays(g.TRIANGLES,0,3);g.readPixels(0,y,1,1,g.RGBA,g.FLOAT,one);}}
 g.disable(g.SCISSOR_TEST);g.bindFramebuffer(g.FRAMEBUFFER,null);g.useProgram(Q);set(Q,{...S.uniforms,samples:S.samples});
 g.bindTexture(g.TEXTURE_2D,buf[S.samples%2].t);g.drawArrays(g.TRIANGLES,0,3);msg=c.toDataURL('image/webp',.95);
}catch(e){msg='ERROR '+e;}
document.body.innerHTML='<pre id="out"></pre>';document.getElementById('out').textContent=msg;
</script></body>"""


def unit(v: list[float]) -> list[float]:
    return [x / math.hypot(*v) for x in v]


def render(size: tuple[int, int], samples: int) -> bytes:
    """Return the image as WebP."""
    uniforms = SCENE | {"axis": unit(SCENE["axis"]), "light": unit(SCENE["light"]), "res": list(size),
                        "corner": CORNER * size[0] / SIZE[0]}
    scene = {"w": size[0], "h": size[1], "samples": samples, "uniforms": uniforms, "show": SHOW,
             "shader": SHADER.replace("COUNT", str(len(SCENE["shells"])))}
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "scene.html"
        html.write_text(PAGE.replace("__SCENE__", json.dumps(scene)), encoding="utf-8")
        angle = "--use-angle=metal" if Path("/System/Library").exists() else "--use-gl=angle"
        result = subprocess.run(
            [find_chrome(), "--headless=new", angle, "--ignore-gpu-blocklist", f"--user-data-dir={tmp}/profile",
             "--dump-dom", html.as_uri()], capture_output=True, text=True, timeout=400)
    match = re.search(r"data:image/webp;base64,([A-Za-z0-9+/=]+)", result.stdout)
    if not match:
        raise SystemExit(f"Render failed: {result.stdout[-600:] or result.stderr[-600:]}")
    return base64.b64decode(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true", help="half size, few samples")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "hero.webp"
    path.write_bytes(render((1200, 480), 40) if args.preview else render(SIZE, SAMPLES))
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
