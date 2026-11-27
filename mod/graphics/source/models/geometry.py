"""Original faceted profile surfaces for authored character meshes.
Coordinates are FF7 authoring space (512 units per metre, Y down).
"""
import numpy as np
from fs7.preview import rigs

def loft(centers,radii,x,z,n=8):
    centers=np.asarray(centers);x=np.asarray(x);z=np.asarray(z)
    vs=np.array([c+x*np.cos(a)*rx+z*np.sin(a)*rz for c,(rx,rz) in zip(centers,radii) for a in np.linspace(0,2*np.pi,n,endpoint=False)])
    faces=[]
    for k in range(len(centers)-1):
        for i in range(n):
            a=k*n+i; b=k*n+(i+1)%n
            faces.extend([(a,b,b+n),(a,b+n,a+n)])
    # Orient each surface away from its cross-section's centre.
    tris=[]
    for f in faces:
        t=vs[list(f)];k=min(f)//n
        center=(centers[k]+centers[min(k+1,len(centers)-1)])/2
        if np.dot(np.cross(t[1]-t[0],t[2]-t[0]),t.mean(0)-center)<0:t=t[[0,2,1]]
        tris.append(t)
    for k,sign in [(0,-1),(len(centers)-1,1)]:
        direction=(centers[-1]-centers[0])*sign
        for i in range(n):
            t=np.array([centers[k],vs[k*n+i],vs[k*n+(i+1)%n]])
            if np.dot(np.cross(t[1]-t[0],t[2]-t[0]),direction)<0:t=t[[0,2,1]]
            tris.append(t)
    return tris

def oval(c,size,rot=(0,0,0),n=8,rings=5):
    c=np.asarray(c);s=np.asarray(size)/2;r=rigs._rot(rot)
    angles=np.linspace(-np.pi/2,np.pi/2,rings)
    return loft([c+r[:,1]*np.sin(a)*s[1] for a in angles],[(np.cos(a)*s[0],np.cos(a)*s[2]) for a in angles],r[:,0],r[:,2],n)

def tube(a,b,r,flat=1,n=8):
    a=np.asarray(a);b=np.asarray(b);w=b-a;w/=np.linalg.norm(w)
    up=np.array([0.,-1,0]) if abs(w[1])<.95 else np.array([0.,0,-1])
    x=np.cross(w,up);x/=np.linalg.norm(x);z=np.cross(w,x)
    return loft([a,a+(b-a)*.2,a+(b-a)*.8,b],[(r[0]*flat,r[0]),(r[0]*flat*.96,r[0]*.96),(r[1]*flat,r[1]),(r[1]*flat*.88,r[1]*.88)],x,z,n)

def taper(a,b,r,n=5):
    """Compact closed taper, for small toes and shanks."""
    a=np.asarray(a,float);b=np.asarray(b,float);w=b-a;w/=np.linalg.norm(w)
    seed=np.array([0.,-1,0]) if abs(w[1])<.95 else np.array([0.,0,-1])
    x=np.cross(w,seed);x/=np.linalg.norm(x);z=np.cross(w,x)
    return loft([a,b],[(r[0],r[0]),(r[1],r[1])],x,z,n)

def feather(a,b,width,normal=(1,0,0),bend=0):
    """A thick six-sided feather with a raised central shaft; 8 triangles."""
    a=np.asarray(a,float);b=np.asarray(b,float);normal=np.asarray(normal,float)
    normal/=np.linalg.norm(normal);w=b-a;side=np.cross(w,normal);side/=np.linalg.norm(side)
    mid=a+w*.48+normal*bend
    v=np.array([a,mid+side*width,b,mid-side*width,mid+normal*max(width*.22,1),mid-normal*max(width*.15,1)])
    faces=[(0,1,4),(1,2,4),(2,3,4),(3,0,4),(1,0,5),(2,1,5),(3,2,5),(0,3,5)]
    out=[]
    for f in faces:
        t=v[list(f)]
        if np.dot(np.cross(t[1]-t[0],t[2]-t[0]),t.mean(0)-mid)<0:t=t[[0,2,1]]
        out.append(t)
    return out

def crest(points,thickness=8):
    """Extruded concave crest in the YZ plane, fan triangles about its lower base."""
    p=np.asarray(points,float); a=p.copy();b=p.copy();a[:,0]-=thickness/2;b[:,0]+=thickness/2
    out=[]
    # The contour must be star-shaped about the first (lower) vertex.
    for i in range(1,len(p)-1):
        out.extend([a[[0,i+1,i]],b[[0,i,i+1]]])
    for i in range(len(p)):
        j=(i+1)%len(p);out.extend([np.array([a[i],a[j],b[j]]),np.array([a[i],b[j],b[i]])])
    t=np.asarray(out)
    volume=np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6
    return t[:,[0,2,1]] if volume<0 else t
