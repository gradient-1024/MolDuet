"""Flag only carbon cumulene chains with distinguishable terminal ligands.

This is an unsupported-class screen, not a stereochemical conflict test.
Canonical symmetry classes incorporate the complete labelled molecular graph;
different classes are sufficient to establish non-equivalent terminal ligands.
Explicit H atoms prevent conflating H with a carbon substituent.
"""
from rdkit import Chem

def cumulene_details(m):
    h=Chem.AddHs(Chem.Mol(m),addCoords=False)
    ranks=list(Chem.CanonicalRankAtoms(h,breakTies=False,includeChirality=True))
    adj={}
    for b in h.GetBonds():
        a,c=b.GetBeginAtom(),b.GetEndAtom()
        if b.GetBondType()==Chem.BondType.DOUBLE and a.GetAtomicNum()==c.GetAtomicNum()==6:
            adj.setdefault(a.GetIdx(),set()).add(c.GetIdx())
            adj.setdefault(c.GetIdx(),set()).add(a.GetIdx())
    visited=set();out=[]
    for start in sorted(adj):
        if start in visited:continue
        component=set();stack=[start]
        while stack:
            x=stack.pop()
            if x in component:continue
            component.add(x);stack.extend(adj[x]-component)
        visited.update(component)
        ends=sorted(x for x in component if len(adj[x])==1)
        if len(component)<3 or len(ends)!=2 or any(len(adj[x])>2 for x in component):continue
        path=[ends[0]]
        while path[-1]!=ends[1]:
            path.append(next(x for x in adj[path[-1]] if x not in path))
        if any(h.GetAtomWithIdx(x).GetDegree()!=2 for x in path[1:-1]):continue
        terminals=[]
        for end,inner in [(path[0],path[1]),(path[-1],path[-2])]:
            subs=[a for a in h.GetAtomWithIdx(end).GetNeighbors() if a.GetIdx()!=inner]
            terminals.append(dict(atom=end,substituents=[dict(atom=a.GetIdx(),element=a.GetSymbol(),isotope=a.GetIsotope(),symmetry_class=ranks[a.GetIdx()]) for a in subs],distinguishable=len(subs)==2 and ranks[subs[0].GetIdx()]!=ranks[subs[1].GetIdx()]))
        out.append(dict(chain=path,double_bonds=len(path)-1,class_if_stereogenic='axial_cumulene' if (len(path)-1)%2==0 else 'geometric_cumulene',terminals=terminals,requires_separate_certificate=all(t['distinguishable'] for t in terminals)))
    return out

def has_unsupported_cumulene(m):
    return any(x['requires_separate_certificate'] for x in cumulene_details(m))
