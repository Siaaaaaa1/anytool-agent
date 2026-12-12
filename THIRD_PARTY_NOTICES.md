# Third-party notices

- [AgentEvolver](https://github.com/modelscope/AgentEvolver) provides the basis for the adapted AppWorld service, task generation and reward components under `runtime/`. See the [Apache 2.0 license](licenses/AgentEvolver.txt).
- [veRL](https://github.com/verl-project/verl) provides the policy optimization backend. This distribution includes a modified copy under `third_party/verl/`. See the [license](third_party/verl/LICENSE) and [notice](third_party/verl/Notice.txt).
- [AppWorld](https://github.com/StonyBrookNLP/appworld) provides the sandbox and benchmark. The [software license](licenses/AppWorld.txt) and [protected data terms](licenses/AppWorld-data.txt) apply to their respective components. The training records are distributed in `resources/appworld.bundle`. The optional API catalog in `runtime/scripts/datagen/catalog.bundle` and counterexamples in `tests/fixtures/counterexamples.bundle` use the same encrypted format. Public redistribution of protected material and its derivatives must remain encrypted. The official dataset is downloaded separately.
- [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) is downloaded from its publisher. The upstream model terms apply.
- The project page includes local subsets of [DM Sans](docs/assets/fonts/dm-sans-OFL.txt), [IBM Plex Mono](docs/assets/fonts/ibm-plex-mono-OFL.txt) and [Source Serif 4](docs/assets/fonts/source-serif-4-OFL.txt) under the SIL Open Font License.

These notices cover the listed third-party components.
