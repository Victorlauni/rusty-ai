//! `rmcp` server handler for the avatar tools/resources over stdio and Streamable HTTP.

use crate::catalog::{self, CAPABILITIES_URI, MCP_PROTOCOL_HTTP};
use crate::error::ToolError;
use crate::host::AvatarHost;
use crate::host::ToolCallOutcome;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, Content, CustomRequest, CustomResult, ErrorCode,
    Implementation, InitializeRequestParams, InitializeResult, ListResourcesResult,
    ListToolsResult, PaginatedRequestParams, ProtocolVersion, ReadResourceRequestParams,
    ReadResourceResult, Resource, ResourceContents, ServerCapabilities, ServerInfo, Tool,
};
use rmcp::service::{RequestContext, RoleServer, ServiceExt};
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{ErrorData as McpError, ServerHandler};
use serde_json::Value;
use std::future::Future;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportKind {
    Stdio,
    HttpStreamable,
}

#[derive(Clone)]
pub struct AvatarServer {
    host: Arc<AvatarHost>,
    transport: TransportKind,
}

impl AvatarServer {
    pub fn stdio(host: Arc<AvatarHost>) -> Self {
        Self {
            host,
            transport: TransportKind::Stdio,
        }
    }

    pub fn http(host: Arc<AvatarHost>) -> Self {
        Self {
            host,
            transport: TransportKind::HttpStreamable,
        }
    }

    fn fallback_protocol_version(&self) -> ProtocolVersion {
        match self.transport {
            TransportKind::Stdio => ProtocolVersion::V_2024_11_05,
            TransportKind::HttpStreamable => ProtocolVersion::V_2025_03_26,
        }
    }

    fn tool_list(&self) -> Result<Vec<Tool>, McpError> {
        serde_json::from_value(catalog::tool_definitions()).map_err(|e| {
            McpError::internal_error(format!("invalid tool schema catalog: {e}"), None)
        })
    }
}

impl ServerHandler for AvatarServer {
    fn get_info(&self) -> ServerInfo {
        let capabilities = ServerCapabilities::builder()
            .enable_tools()
            .enable_resources()
            .build();
        ServerInfo::new(capabilities)
            .with_protocol_version(self.fallback_protocol_version())
            .with_server_info(Implementation::new(
                "rusty-ai-avatar",
                env!("CARGO_PKG_VERSION"),
            ))
    }

    fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<InitializeResult, McpError>> + Send + '_ {
        let requested = request.protocol_version.clone();
        let result = if self.transport == TransportKind::HttpStreamable
            && requested.as_str() < MCP_PROTOCOL_HTTP
        {
            Err(McpError::invalid_params(
                "Streamable HTTP requires MCP protocol 2025-03-26 or newer",
                None,
            ))
        } else {
            let known = ProtocolVersion::KNOWN_VERSIONS
                .iter()
                .any(|v| v == &requested);
            let info = self.get_info();
            let info = if known {
                info.with_protocol_version(requested)
            } else {
                info
            };
            context.peer.set_peer_info(request);
            Ok(info)
        };
        std::future::ready(result)
    }

    fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListToolsResult, McpError>> + Send + '_ {
        let result = self.tool_list().map(ListToolsResult::with_all_items);
        std::future::ready(result)
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        catalog::tool_by_name(name).and_then(|value| serde_json::from_value::<Tool>(value).ok())
    }

    fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<CallToolResult, McpError>> + Send + '_ {
        let name = request.name.to_string();
        let args: Value = match request.arguments {
            Some(map) => Value::Object(map),
            None => Value::Object(serde_json::Map::new()),
        };
        let outcome = self.host.call_tool(&name, &args);
        let pretty = serde_json::to_string_pretty(&outcome.result)
            .unwrap_or_else(|_| outcome.result.to_string());
        let result = if outcome.is_error {
            CallToolResult::error(vec![Content::text(pretty)])
        } else {
            CallToolResult::success(vec![Content::text(pretty)])
        };
        std::future::ready(Ok(result))
    }

    /// `rmcp` deserializes `tools/call` params strictly, so non-object `arguments` (e.g. `[]`)
    /// fall through to `CustomRequest`. Convert those back into our `invalid_params` tool
    /// result envelope instead of a JSON-RPC -32601/-32602 protocol error.
    fn on_custom_request(
        &self,
        request: CustomRequest,
        _context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<CustomResult, McpError>> + Send + '_ {
        let result = if request.method == "tools/call" {
            let params = request.params.unwrap_or(Value::Null);
            let outcome = match params.as_object() {
                Some(obj) => {
                    let name = obj.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = obj
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    self.host.call_tool(name, &args)
                }
                None => {
                    let call_id = uuid::Uuid::new_v4().to_string();
                    ToolCallOutcome {
                        result: ToolError::new("invalid_params", "arguments must be a JSON object")
                            .envelope("tools/call", &call_id),
                        is_error: true,
                    }
                }
            };
            let pretty = serde_json::to_string_pretty(&outcome.result)
                .unwrap_or_else(|_| outcome.result.to_string());
            let tool_result = if outcome.is_error {
                CallToolResult::error(vec![Content::text(pretty)])
            } else {
                CallToolResult::success(vec![Content::text(pretty)])
            };
            Ok(CustomResult::new(
                serde_json::to_value(&tool_result).unwrap_or(Value::Null),
            ))
        } else {
            Err(McpError::new(
                ErrorCode::METHOD_NOT_FOUND,
                request.method,
                None,
            ))
        };
        std::future::ready(result)
    }

    fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListResourcesResult, McpError>> + Send + '_ {
        let resources: Result<Vec<Resource>, _> = serde_json::from_value(serde_json::json!([
            {
                "uri": CAPABILITIES_URI,
                "name": "avatar-capabilities",
                "description": "Supported avatar emotions, gestures, visemes, targets, postures and limits.",
                "mimeType": "application/json"
            }
        ]));
        let result = match resources {
            Ok(resources) => Ok(ListResourcesResult::with_all_items(resources)),
            Err(e) => Err(McpError::internal_error(
                format!("invalid resource catalog: {e}"),
                None,
            )),
        };
        std::future::ready(result)
    }

    fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ReadResourceResult, McpError>> + Send + '_ {
        let result = if request.uri == CAPABILITIES_URI {
            Ok(ReadResourceResult::new(vec![
                ResourceContents::TextResourceContents {
                    uri: request.uri,
                    mime_type: Some("application/json".to_string()),
                    text: catalog::capabilities_pretty(),
                    meta: None,
                },
            ]))
        } else {
            Err(McpError::resource_not_found(
                format!("unknown resource '{}'", request.uri),
                None,
            ))
        };
        std::future::ready(result)
    }
}

/// Build the Streamable HTTP rmcp service (stateless JSON responses; same-origin Host validation
/// stays behind `rusty-ai-web`'s middleware, with rmcp's own loopback host allow-list enabled
/// unless `allowed_hosts` is empty).
pub fn http_service(
    host: Arc<AvatarHost>,
    allowed_hosts: Vec<String>,
) -> StreamableHttpService<AvatarServer, LocalSessionManager> {
    let mut config = StreamableHttpServerConfig::default()
        .with_stateful_mode(false)
        .with_json_response(true)
        .with_sse_keep_alive(None)
        .with_sse_retry(None);
    config = if allowed_hosts.is_empty() {
        config.disable_allowed_hosts()
    } else {
        config.with_allowed_hosts(allowed_hosts)
    };
    StreamableHttpService::new(
        move || Ok(AvatarServer::http(Arc::clone(&host))),
        Arc::new(LocalSessionManager::default()),
        config,
    )
}

/// Serve the stdio MCP transport until stdin closes (protocol lines on stdout, no logs on stdout).
pub async fn serve_stdio(host: Arc<AvatarHost>) -> Result<(), std::io::Error> {
    let service = AvatarServer::stdio(host)
        .serve(rmcp::transport::stdio())
        .await
        .map_err(|e| std::io::Error::other(format!("avatar stdio initialize failed: {e}")))?;
    service
        .waiting()
        .await
        .map_err(|e| std::io::Error::other(format!("avatar stdio task failed: {e}")))?;
    Ok(())
}
