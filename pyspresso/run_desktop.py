import sys


if __name__ == "__main__":
    if "--native-dialog" in sys.argv:
        from pyspresso_app.native_dialog import main
    elif "--operation-worker" in sys.argv:
        from pyspresso_app.operation_worker import main
    else:
        from pyspresso_app.desktop import main

    main()