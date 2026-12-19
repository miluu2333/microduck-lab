#!/usr/bin/env python3
import sys
from cockpit_app import main

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        import diagnostics

        diagnostics.run()
    else:
        main()
