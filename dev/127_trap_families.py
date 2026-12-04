"""Trap-visible families of ToL (owner, 2026-12-04): which of tol256's 5,039 families could never appear on a trap camera.

Usage:
  dev/127_trap_families.py count OUT_COUNTS              # training images per family, streamed from the train parquet
  dev/127_trap_families.py rule COUNTS OUT_VERDICTS      # remove / borderline / keep per family, with totals

Draft rule (not yet approved): remove bacteria, viruses, Chromista, Protozoa other than slime moulds, marine and
freshwater algae, seagrasses, fossil taxa, the wholly aquatic or microscopic animal phyla, polychaetes, aquatic
flatworms, bivalves, cephalopods, chitons, marine and freshwater snails, aquatic crustaceans (land isopods, land and
hermit crabs, sand hoppers kept), fishes, tunicates, whales and sirenians. Borderline families are listed for the owner.
"""
import collections, csv, sys
import pandas as pd

TRAIN = "/data/datasets/tol256/train/train.parquet"


def count(out):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    f = pq.ParquetFile(TRAIN)
    cnt = collections.Counter()
    for i in range(f.metadata.num_row_groups):
        t = f.read_row_group(i, columns=["set", "familyKey"])
        vc = pc.value_counts(t.filter(pc.equal(t["set"], "2"))["familyKey"])
        for v, c in zip(vc.field(0).to_pylist(), vc.field(1).to_pylist()):
            cnt[v] += c
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["familyKey", "n"])
        w.writerows(cnt.most_common())
    print(len(cnt), "families,", sum(cnt.values()), "training images")


RM_KING = {'Bacteria', 'Viruses', 'Chromista'}
RM_PHYLA = {'Rhodophyta', 'Chlorophyta', 'Charophyta', 'none:phylum:Leveilleites', 'Cnidaria', 'Echinodermata', 'Porifera',
            'Ctenophora', 'Brachiopoda', 'Bryozoa', 'Tardigrada', 'Nematoda', 'Nemertea', 'Rotifera', 'Sipuncula', 'Phoronida',
            'Acanthocephala', 'Xenacoelomorpha', 'Hemichordata', 'Priapulida', 'Chaetognatha', 'none:phylum:Tullimonstrum',
            'none:phylum:Lagenochitinidae', 'Entoprocta', 'Gastrotricha', 'Kinorhyncha', 'Loricifera', 'Cycliophora',
            'Gnathostomulida', 'Micrognathozoa', 'Orthonectida', 'Dicyemida', 'Placozoa'}
RM_CLASS = {'Polychaeta', 'Turbellaria', 'Bivalvia', 'Cephalopoda', 'Polyplacophora', 'Scaphopoda', 'Monoplacophora',
            'Maxillopoda', 'Branchiopoda', 'Merostomata', 'Copepoda', 'Ostracoda', 'Pycnogonida', 'Thecostraca', 'Hexanauplia',
            'Ichthyostraca', 'Cephalocarida', 'Remipedia', 'Actinopterygii', 'Elasmobranchii', 'Holocephali', 'Myxini',
            'Petromyzonti', 'Sarcopterygii', 'Ascidiacea', 'Thaliacea', 'Leptocardii', 'Appendicularia', 'none:class:Ascalaboidae'}
RM_ORDER = {'Cetacea', 'Sirenia'}
RM_FAM = {'Zosteraceae', 'Posidoniaceae', 'Cymodoceaceae'}
LAND_SNAIL_ORDERS = {'Stylommatophora', 'Systellommatophora', 'Ellobiida'}
LAND_SNAIL_FAM = {'Cyclophoridae', 'Helicinidae', 'Pomatiidae', 'Aciculidae', 'Diplommatinidae', 'Pupinidae', 'Neocyclotidae',
                  'Megalomastomatidae', 'Annulariidae', 'Truncatellidae'}
LAND_CRUST = {'Porcellionidae', 'Armadillidiidae', 'Ligiidae', 'Philosciidae', 'Oniscidae', 'Trachelipodidae', 'Armadillidae',
              'Agnaridae', 'Cylisticidae', 'Platyarthridae', 'Trichoniscidae', 'Styloniscidae', 'Eubelidae', 'Scleropactidae',
              'Halophilosciidae', 'Detonidae', 'Tylidae', 'Gecarcinidae', 'Coenobitidae', 'Talitridae'}
BORDER = {'Phocidae', 'Otariidae', 'Odobenidae', 'Cheloniidae', 'Dermochelyidae', 'Spheniscidae', 'Cambaridae', 'Astacidae',
          'Parastacidae', 'Ocypodidae', 'Grapsidae', 'Sesarmidae', 'Lymnaeidae', 'Planorbidae', 'Physidae', 'Ampullariidae',
          'Viviparidae', 'Neritidae'}
def verdict(r):
    if r.f in BORDER or (r.k == 'Protozoa' and r.ph == 'Mycetozoa'): return 'borderline'
    if r.k in RM_KING or r.k == 'Protozoa' or r.ph in RM_PHYLA or r.c in RM_CLASS or r.o in RM_ORDER or r.f in RM_FAM: return 'remove'
    if r.ph == 'Platyhelminthes' and r.f != 'Geoplanidae': return 'remove'
    if r.c == 'Gastropoda' and r.o not in LAND_SNAIL_ORDERS and r.f not in LAND_SNAIL_FAM: return 'remove'
    if r.c == 'Malacostraca' and r.f not in LAND_CRUST: return 'remove'
    return 'keep'


def rule(counts, out):
    d = pd.read_csv(counts)
    p = d.familyKey.str.split("|", expand=True)
    d["k"], d["ph"], d["c"], d["o"], d["f"] = p[0], p[1], p[2], p[3], p[4]
    d["verdict"] = d.apply(verdict, axis=1)
    t = d.groupby("verdict").n.agg(["sum", "count"])
    t["share %"] = 100 * t["sum"] / d.n.sum()
    print(t.round(2).to_string())
    print(d[d.verdict == "borderline"].sort_values("n", ascending=False)[["familyKey", "n"]].to_string(index=False))
    d.to_csv(out, index=False)


if __name__ == "__main__":
    {"count": count, "rule": rule}[sys.argv[1]](*sys.argv[2:])
