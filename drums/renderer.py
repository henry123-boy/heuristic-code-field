import bpy,numpy as np,world as f3
def net(S):
 S=np.pad(S,1,constant_values=-1)
 _,Y,Z=S.shape
 A=S.ravel()
 B=A>0
 U=np.zeros((len(A),4),'f')
 F=[]
 E=np.eye(3)
 for i,(s,t,u)in enumerate(((Y*Z,Z,1),(Z,1,Y*Z),(1,Y*Z,Z))):
  a=np.where(B[s:]!=B[:-s])[0]
  w=A[a]/(A[a]-A[a+s])
  L=np.array([a,a-t,a-t-u,a-u]).T
  p=np.stack(np.unravel_index(a,S.shape),1)+w[:,None]*E[i]
  for l in L.T:
   U[l,:3]+=p
   U[l,3]+=1
  F.append(L[:,[0,1,2,0,2,3]])
 m=U[:,3]>0
 return U[m,:3]/U[m,3:]-1,(m.cumsum()-1)[np.vstack(F).reshape(-1,3)]
def unpack_scene():
 v,f=net(f3.grid())
 _,C,D=f3.values(v)
 return f3.pos(v),f,C,D
def render(cameras,f,path='render/'):
 b=bpy.ops
 if not bpy.app.background:raise RuntimeError
 b.wm.read_factory_settings()
 s=bpy.context.scene;r=s.render;g=s.cycles;k=s.camera
 m=s.objects['Cube'].data
 m.clear_geometry()
 V,F,C,D=unpack_scene()
 m.from_pydata(V.tolist(),[],F.tolist())
 a=m.color_attributes.new('A','FLOAT_COLOR','POINT')
 h=m.materials[0]
 h.cycles.emission_sampling='NONE'
 r.use_persistent_data=1
 w=h.node_tree;n=w.nodes.new;l=w.links.new
 v=n('ShaderNodeVertexColor');v.layer_name='A';e=n('ShaderNodeEmission')
 l(v.outputs[0],e.inputs[0]);l(e.outputs[0],w.nodes['Material Output'].inputs[0])
 s.world.use_nodes=0;s.world.color=[1]*3
 s.view_settings.view_transform='Raw'
 r.engine='CYCLES'
 g.samples=8;g.pixel_filter_type='BOX'
 g.use_denoising=g.use_adaptive_sampling=r.dither_intensity=0
 r.resolution_x=r.resolution_y=800
 k.data.lens=36*f/800
 p=np.ones((len(V),4),'f')
 for i,T in cameras:
  T=np.asarray(T).reshape(3,4).ravel()
  t=T[3::4]
  p[:,:3]=f3.color(C,D,-t/np.linalg.norm(t))
  a.data.foreach_set('color',p.ravel())
  k.matrix_world=type(k.matrix_world)([*T.reshape(3,4).tolist(),[0,0,0,1]])
  r.filepath=path+str(i)+'.png'
  b.render.render(write_still=1)
