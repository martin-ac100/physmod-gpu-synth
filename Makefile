.PHONY: check test server tui web fmt

check:
	cargo check --workspace

test:
	cargo test --workspace

server:
	cargo run --release -p phys-server

tui:
	cargo run -p phys-tui

web:
	python3 -m http.server 8080 --directory web-ui

fmt:
	cargo fmt --all
