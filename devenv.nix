{ pkgs, inputs, ... }:

let
  old = import inputs.nixpkgs-llvm17 { inherit (pkgs.stdenv.hostPlatform) system; };
  llvm = old.llvmPackages_17;
  aliases = pkgs.runCommand "hutter-tool-aliases" { } ''
    mkdir -p $out/bin
    ln -s ${llvm.clang}/bin/clang++ $out/bin/clang++-17
    ln -s ${llvm.clang}/bin/clang $out/bin/clang-17
    ln -s ${llvm.llvm}/bin/llvm-profdata $out/bin/llvm-profdata-17
    ln -s ${pkgs.upx}/bin/upx $out/bin/upx-ucl
  '';
in
{
  packages = [
    aliases
    llvm.llvm
    pkgs.upx
    pkgs.binutils
    pkgs.gnumake
    pkgs.bash
    pkgs.uv
    pkgs.time
  ];

  env = {
    LD_LIBRARY_PATH = "/run/opengl-driver/lib";
    TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";
    PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True";
  };

  enterShell = ''
    clang++-17 --version | head -1
  '';
}
