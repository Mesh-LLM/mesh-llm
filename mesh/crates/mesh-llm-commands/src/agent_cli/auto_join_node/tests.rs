use super::{
    BackgroundNodeOptions, LOOKS_WITHOUT_A_NODE, NodeLifetime, client_args, spawn, wait_for_models,
};
use clap::Parser;
use mesh_llm_cli::Cli;
use std::process::{Child, Command};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// The child's arguments for a launcher invoked as `argv`.
fn child_args(argv: &[&str], port: u16, console_port: Option<u16>) -> Vec<String> {
    let cli = Cli::parse_from(argv);
    let options = BackgroundNodeOptions {
        joining: &cli.joining,
        config: cli.config.as_deref(),
    };
    client_args(port, console_port, options)
        .into_iter()
        .map(|arg| arg.into_string().expect("UTF-8 argument"))
        .collect()
}

#[test]
fn child_without_joining_flags_auto_joins_over_nostr() {
    assert_eq!(
        child_args(&["mesh-llm", "goose"], 9337, Some(3131)),
        [
            "client",
            "--auto",
            "--port",
            "9337",
            "--console",
            "3131",
            "--mesh-discovery-mode",
            "nostr",
        ]
    );
}

#[test]
fn child_keeps_the_mdns_discovery_mode() {
    assert_eq!(
        child_args(
            &["mesh-llm", "--mesh-discovery-mode", "mdns", "claude"],
            9337,
            Some(3131),
        ),
        [
            "client",
            "--auto",
            "--port",
            "9337",
            "--console",
            "3131",
            "--mesh-discovery-mode",
            "mdns",
        ]
    );
}

#[test]
fn child_keeps_every_join_token_in_order() {
    assert_eq!(
        child_args(
            &["mesh-llm", "--join", "token-a", "-j", "token-b", "pi"],
            9447,
            None,
        ),
        [
            "client",
            "--auto",
            "--port",
            "9447",
            "--mesh-discovery-mode",
            "nostr",
            "--join",
            "token-a",
            "--join",
            "token-b",
        ]
    );
}

#[test]
fn child_keeps_join_files_and_the_mode_together() {
    assert_eq!(
        child_args(
            &[
                "mesh-llm",
                "--mesh-discovery-mode",
                "mdns",
                "--join-file",
                "invite.token",
                "opencode",
            ],
            9337,
            None,
        ),
        [
            "client",
            "--auto",
            "--port",
            "9337",
            "--mesh-discovery-mode",
            "mdns",
            "--join-file",
            "invite.token",
        ]
    );
}

#[test]
fn child_reads_the_config_named_on_the_command_line() {
    let args = child_args(
        &["mesh-llm", "--config", "my mesh.toml", "claude"],
        9337,
        Some(3131),
    );
    assert!(
        args.windows(2)
            .any(|pair| pair == ["--config", "my mesh.toml"])
    );

    let argv = std::iter::once("mesh-llm".to_string()).chain(args);
    let child = Cli::parse_from(mesh_llm_cli::normalize_runtime_surface_args(argv).normalized);
    assert!(child.node.client);
    assert_eq!(child.config.as_deref(), Some("my mesh.toml".as_ref()));
}

#[test]
fn child_looks_for_the_mesh_named_with_discover() {
    let args = child_args(&["mesh-llm", "--discover=office", "goose"], 9337, None);
    assert!(
        args.iter().any(|arg| arg == "--discover=office"),
        "{args:?}"
    );

    let argv = std::iter::once("mesh-llm".to_string()).chain(args);
    let child = Cli::parse_from(mesh_llm_cli::normalize_runtime_surface_args(argv).normalized);
    assert!(child.node.client);
    assert!(child.joining.auto);
    assert_eq!(child.joining.discover.as_deref(), Some("office"));
}

#[test]
fn child_keeps_a_discover_without_a_name() {
    let args = child_args(&["mesh-llm", "--discover", "goose"], 9337, None);
    assert!(args.iter().any(|arg| arg == "--discover"), "{args:?}");

    let argv = std::iter::once("mesh-llm".to_string()).chain(args);
    let child = Cli::parse_from(mesh_llm_cli::normalize_runtime_surface_args(argv).normalized);
    assert!(child.node.client);
    assert_eq!(child.joining.discover.as_deref(), Some(""));
}

#[test]
fn a_config_the_node_would_refuse_is_reported_before_it_starts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("missing.toml");
    let malformed = dir.path().join("malformed.toml");
    std::fs::write(&malformed, "[runtime\n").expect("write the config");
    let cli = Cli::parse_from(["mesh-llm", "claude"]);
    for config in [&missing, &malformed] {
        let options = BackgroundNodeOptions {
            joining: &cli.joining,
            config: Some(config),
        };
        let error =
            spawn(9337, None, options, NodeLifetime::Terminal).expect_err("the config is refused");
        let name = config.file_name().and_then(|name| name.to_str()).unwrap();
        assert!(format!("{error:#}").contains(name), "{error:#}");
    }
}

#[test]
fn a_running_node_does_not_take_over_the_settings_of_a_new_one() {
    let flags = |argv: &[&str]| {
        let cli = Cli::parse_from(argv);
        let options = BackgroundNodeOptions {
            joining: &cli.joining,
            config: cli.config.as_deref(),
        };
        options.flags_for_a_new_node()
    };
    assert!(flags(&["mesh-llm", "claude"]).is_empty());
    let all = [
        ["--config", "a.toml"],
        ["--join", "token"],
        ["--join-file", "f"],
        ["--mesh-discovery-mode", "mdns"],
    ];
    let argv = [
        &["mesh-llm"],
        &all.concat()[..],
        &["--discover=office", "claude"],
    ]
    .concat();
    let mut expected = all.map(|[flag, _]| flag).to_vec();
    expected.push("--discover");
    assert_eq!(flags(&argv), expected);
}

/// A node that has already stopped with code 3.
fn stopped_node() -> Child {
    let (shell, flag) = if cfg!(windows) {
        ("cmd", "/c")
    } else {
        ("sh", "-c")
    };
    let mut node = Command::new(shell)
        .args([flag, "exit 3"])
        .spawn()
        .expect("start a node");
    node.wait().expect("wait for the node");
    node
}

async fn listen() -> (TcpListener, u16) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("address").port();
    (listener, port)
}

async fn answer(mut stream: TcpStream, body: &str) {
    let _ = stream.read(&mut [0; 1024]).await;
    let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n", body.len());
    let reply = format!("{head}connection: close\r\n\r\n{body}");
    let _ = stream.write_all(reply.as_bytes()).await;
}

async fn list_one_model(api: TcpListener) {
    loop {
        let (stream, _) = api.accept().await.expect("accept");
        answer(stream, r#"{"data":[{"id":"org/model"}]}"#).await;
    }
}

/// Wait with a node that has stopped.
async fn wait_on(port: u16, console_port: u16) -> anyhow::Result<Vec<String>> {
    let client = reqwest::Client::builder().no_proxy().build()?;
    let mut node = stopped_node();
    let url = format!("http://127.0.0.1:{port}/v1/models");
    let poll = Duration::from_millis(1);
    let models = wait_for_models(&client, &url, Some(console_port), Some(&mut node), poll).await?;
    Ok(models.names)
}

#[tokio::test]
async fn a_node_that_stopped_is_reported_instead_of_awaited() {
    let ((api, port), (console, console_port)) = (listen().await, listen().await);
    drop((api, console));
    let error = wait_on(port, console_port)
        .await
        .expect_err("nothing answers");
    assert!(error.to_string().contains("has stopped"), "{error}");
}

#[tokio::test]
async fn a_stopped_node_does_not_hide_the_one_that_answers() {
    let ((api, port), (console, console_port)) = (listen().await, listen().await);
    drop(console);
    tokio::spawn(list_one_model(api));
    let models = wait_on(port, console_port).await.expect("models");
    assert_eq!(models, ["org/model"]);
}

/// The other node holds no port yet, or a console port of its own.
#[tokio::test]
async fn a_stopped_node_does_not_hide_one_that_cannot_be_seen_yet() {
    let ((api, port), (console, console_port)) = (listen().await, listen().await);
    drop(console);
    tokio::spawn(async move {
        // The first look comes before the launcher knows that its node stopped.
        for _ in 0..LOOKS_WITHOUT_A_NODE {
            drop(api.accept().await.expect("accept"));
        }
        list_one_model(api).await;
    });
    let models = wait_on(port, console_port).await.expect("models");
    assert_eq!(models, ["org/model"]);
}

/// The other node misses a look now and then, and has no model yet.
#[tokio::test]
async fn only_looks_in_a_row_without_a_node_count() {
    let ((api, port), (console, console_port)) = (listen().await, listen().await);
    drop(console);
    tokio::spawn(async move {
        for _ in 0..=LOOKS_WITHOUT_A_NODE {
            drop(api.accept().await.expect("accept"));
            let (stream, _) = api.accept().await.expect("accept");
            answer(stream, r#"{"data":[]}"#).await;
        }
        list_one_model(api).await;
    });
    let models = wait_on(port, console_port).await.expect("models");
    assert_eq!(models, ["org/model"]);
}

#[tokio::test]
async fn a_stopped_node_does_not_hide_one_that_starts() {
    let ((api, port), (console, console_port)) = (listen().await, listen().await);
    drop(api);
    tokio::spawn(async move {
        // The launcher asks for the console once its own node has stopped.
        let _asked = console.accept().await.expect("accept");
        let api = TcpListener::bind(("127.0.0.1", port)).await.expect("bind");
        list_one_model(api).await;
    });
    let models = wait_on(port, console_port).await.expect("models");
    assert_eq!(models, ["org/model"]);
}
