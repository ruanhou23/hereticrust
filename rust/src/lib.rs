pub mod backend;
pub mod config;
pub mod dataset;
pub mod math;
pub mod model;
pub mod modifiers;
pub mod runner;
pub mod scorers;
pub mod template;
pub mod tpe;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
