exec(open('step.py').read().split('; print(len(names))')[0]);
for i,n in names:
 if n not in ['gZ8z-'+x for x in ('H2','H3','U1','N5','N6','N7','N8')]:continue
 start=s.index('#'+i+' = PRODUCT(');q=s[start:start+2200];j=int(re.search(r"ITEM_DEFINED_TRANSFORMATION\('','',#11,#(\d+)\)",q)[1]);print(n,j,*(items[str(t)] for t in (j+1,j+2,j+3)))
