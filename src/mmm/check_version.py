import torch, oneccl_bindings_for_pytorch as ccl
print("torch:", torch.__version__)
print("oneCCL:", ccl.git_version)