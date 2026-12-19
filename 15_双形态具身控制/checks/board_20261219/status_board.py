from link_board import *
with connect() as c:
    data=run(c,"""hostname; uptime; date; cat /boot/ver; ls -lah /maixapp/tmp; ls -ld /tmp/duck_verify_1219; ps | grep -E 'launcher|/settings|python' | grep -v grep | cut -c 1-105; free -m; ls -l /maixapp/apps/settings/; ls /var/log; cat /sys/class/net/wlan0/address; dmesg | grep -iE 'oom|error|panic|killed process|segfault|oops' | tail -16; ls -l /maixapp/apps/app.info /boot/board; ls /maixapp; cat /proc/uptime""")
    print(data.decode(errors='replace'))
    if len(sys.argv)>1:Path(sys.argv[1]).write_bytes(data)
