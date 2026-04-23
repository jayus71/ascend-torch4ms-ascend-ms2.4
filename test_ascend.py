import mindspore as ms
print("mindspore:", ms.__version__)
try:
    import te
    print("te: OK")
except Exception as e:
    print("te: FAIL", e)