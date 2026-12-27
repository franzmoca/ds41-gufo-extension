{
  description = "Pinned Gufo source-extension package";
  inputs.gufo.url = "github:franzmoca/gufo/feat/ext-expert-cache-interface";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
    # Packs a model's routed experts into one stripe file per drive.
    apps.x86_64-linux.pack-stripes = let
      pkgs = gufo.inputs.nixpkgs.legacyPackages.x86_64-linux;
      python = pkgs.python3.withPackages (ps: [ ps.numpy ]);
    in {
      type = "app";
      program = "${pkgs.writeShellScript "pack-stripes" ''
        exec ${python}/bin/python3 -u ${self}/tools/ds41/pack_expert_tails.py "$@"
      ''}";
      meta.description = "Pack DeepSeek V4.1 experts into stripe files";
    };
    # Gufo's server command generator, reading this package's provider
    # metadata (draft options included).
    lib.x86_64-linux.mkServe = args: gufo.lib.mkGufoServe (args // {
      system = "x86_64-linux";
      gufo = self.packages.x86_64-linux.default;
    });
  };
}
