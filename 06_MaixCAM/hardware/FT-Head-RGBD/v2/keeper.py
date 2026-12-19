from carrier import *
# Alternative retainer with circular opening for a square 17mm camera seat without screw ears.
a=poly(19.7,[(-26.9,-.3),(-22.6,-4.7),(-5.4,-4.7),(-1.1,-.3),(-1.1,10.3),(-5.4,14.7),(-22.6,14.7),(-26.9,10.3)],2)
a=a.cut(cyl(19,-14,5,8.4,4))
for y in [-24.75,-3.25]:a=a.cut(cyl(19,y,5,1.15,4))
save(a,'03-RGB-Keeper')
