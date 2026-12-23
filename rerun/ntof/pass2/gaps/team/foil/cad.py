"""cad.py -- parts of the MX17 module, bounding boxes in the assembly frame, z relative to the bottom of the 30 mm gas frame. Run: ~/.venvs/cq/bin/python -I cad.py"""
src=open('/home/dylan/PycharmProjects/nTof_x17/docs/detector_spec/field_cage/field_cage_cad.py').read()
i=src.index("    frame = bbox(placed")
src=src[:i]+"""    frame=bbox(placed['Alu gas flange'][0]); z=frame[2]; print('centre',(frame[0]+frame[3])/2,(frame[1]+frame[4])/2)
    cx,cy=(frame[0]+frame[3])/2,(frame[1]+frame[4])/2
    for n,s in sorted(placed.items(),key=lambda k:bbox(k[1][0])[2]):
        b=bbox(s[0]); print('%-42s n=%-3d x %8.2f..%8.2f y %8.2f..%8.2f z %7.2f..%7.2f'%(n[:42],len(s),b[0]-cx,b[3]-cx,b[1]-cy,b[4]-cy,b[2]-z,b[5]-z))
    def planes(nm):
        S=placed[nm][0]; e=TopExp_Explorer(S,TopAbs_FACE); print('==',nm)
        while e.More():
            f=TopoDS.Face_s(e.Current()); b=bbox(f); A=area(f)
            if A>300: print('  area %9.0f x %8.2f..%8.2f y %8.2f..%8.2f z %6.2f..%6.2f %s'%(A,b[0]-cx,b[3]-cx,b[1]-cy,b[4]-cy,b[2]-z,b[5]-z,BRepAdaptor_Surface(f).GetType().name))
            e.Next()
    for nm in ('window flange','Kapton drift','Alu gas flange','Mylar window'): planes(nm)
main()
"""
exec(src,dict(__name__='m',__file__='/home/dylan/PycharmProjects/nTof_x17/docs/detector_spec/field_cage/field_cage_cad.py'))
