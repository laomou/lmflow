// Exercise the real loader after a plugin fails partway through registration.
#[path = "../src/plugin.rs"]
mod plugin;

use lmflow::{KernelRunner, Packet, Timestamp};

#[test]
fn failed_registration_retains_all_published_vtables() {
    // The fixture is supplied by the CTest target. Plain `cargo test` runs this
    // as a no-op rather than failing for lack of a built shared-library probe.
    let Some(directory) = std::env::var_os("LMFLOW_PLUGIN_RETENTION_DIR") else {
        return;
    };
    std::env::set_var("LMFLOW_KERNEL_PATH", directory);

    let Err(error) = plugin::load_kernel_plugins() else {
        panic!("duplicate kernel must fail loading");
    };
    assert!(
        error.contains("failed to register") && error.contains("PluginScale"),
        "unexpected load error: {error}"
    );

    // This vtable came from the earlier, successfully registered plugin. Its
    // handle lived only in the loader's local vector before the later failure.
    let mut earlier = KernelRunner::new("PluginScale", 1, 1).unwrap();
    earlier.set_options_json("{\"delta\":10}").unwrap();
    earlier
        .process(vec![Some(Packet::from_i64(2))], Timestamp(0))
        .unwrap();
    assert_eq!(earlier.try_output(0).unwrap().unwrap().as_i64(), Some(12));
    earlier.close().unwrap();

    // This vtable was published by the plugin that subsequently failed. The
    // loader must retain that library too, not just earlier successes.
    let mut partial = KernelRunner::new("PluginPartialBefore", 0, 1).unwrap();
    partial.process(Vec::new(), Timestamp(0)).unwrap();
    assert_eq!(partial.try_output(0).unwrap().unwrap().as_i64(), Some(23));
    partial.close().unwrap();
}
