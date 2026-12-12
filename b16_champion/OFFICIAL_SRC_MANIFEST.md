# official_src (third-party, not redistributed)

The CNN code imports the `src/` tree of https://github.com/albertovalerio/from-segmentation-to-explanation (Valerio et al., MIT licence) at commit `78f9bff7a83cfba9fb2cb83eb50e2bffddc1b936`, with the three-line change in `official_src.patch` (`modules/training.py`: CacheDataset `num_workers=None` -> `1`). See README.md for the commands. The resulting files are:

| File | SHA-256 |
|---|---|
| `__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `get_segmentation.py` | `151383bc19fb8182a3945b5b72f6d4c281f4ea186434f55f7b241d7dec2127d8` |
| `helpers/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `helpers/config.py` | `20648e94c673886d365d031fe31c2ce3c37aa721f85a9dd2a07caa1c2b13d923` |
| `helpers/prompts.py` | `a155218dd32b6096798fa8f8347b7034264a9951556f27754c73615977c2a340` |
| `helpers/utils.py` | `99b65142ddddc04d1e9a989787575afe3443d14b18ca5d19accc501889d074e9` |
| `main.py` | `6e5677245badd47b054e8b9a4564cb47ac060bb86e04c03866e96c6e73a3277c` |
| `models/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `models/segresnet.py` | `a0d958aef66218f8bc1045a4968ecce21317b7e79bf21eda9c5d8d7b132e640c` |
| `models/swinunetr.py` | `fd6dfc19aff009e609a3b76566e93dd7a438302318b34362c1b51eb89e488a01` |
| `models/unet.py` | `ac1b4fb01a34b6e23c915e4c8109e8ad9a5c28ecd489160642eafcd5062b6c9a` |
| `modules/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `modules/explainability.py` | `c4572e308a2e8b9b9f4cf6a3fc1725af6d222042a4b319ca137612416a87e1ff` |
| `modules/plotting.py` | `887781ce0432d0869bbf2d5d60db46728f030354e96333935e52ab528273a612` |
| `modules/postprocessing.py` | `fd5e94dc3350f0a194721bbde35fbb82cdac40b7f6ef02cbfb2c21684ab467bc` |
| `modules/preprocessing.py` | `bb529bdc5e563b066aa3d509695627520c440de4bbb5932396590c66dba35efa` |
| `modules/training.py` | `fcd44b47a62e550265c2a67f73786679d337de9fa154559ac2220cbac567b260` |
| `report_generator.py` | `f7d810ee4c8f82178091d3348b188d38db1c0e268e94d053a461f0c3e7d14fbc` |
