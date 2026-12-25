use crate::error::ProactiveError;
use rusty_ai_core::config::strip_verbatim_prefix;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleOs {
    Linux,
    Windows,
    Macos,
}

impl ScheduleOs {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Windows => "windows",
            Self::Macos => "macos",
        }
    }

    pub fn current() -> Self {
        if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::Macos
        } else {
            Self::Linux
        }
    }
}

impl FromStr for ScheduleOs {
    type Err = ProactiveError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linux" | "systemd" => Ok(Self::Linux),
            "windows" | "win" | "taskscheduler" => Ok(Self::Windows),
            "macos" | "darwin" | "launchd" => Ok(Self::Macos),
            other => Err(ProactiveError::Execution(format!(
                "unsupported OS '{other}' (expected linux, windows, or macos)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedScheduleFile {
    pub filename: String,
    pub install_hint: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleBundle {
    pub os: ScheduleOs,
    pub generate_only: bool,
    pub files: Vec<RenderedScheduleFile>,
    pub commands: Vec<String>,
}

fn clean_path_str(path: &Path, use_windows_sep: bool) -> String {
    let raw = strip_verbatim_prefix(path).display().to_string();
    if use_windows_sep {
        raw.replace('/', "\\")
    } else {
        raw.replace('\\', "/")
    }
}

fn systemd_quote(s: &str) -> String {
    let escaped_pct = s.replace('%', "%%");
    if escaped_pct
        .chars()
        .any(|c| matches!(c, ' ' | '\t' | '"' | '\\' | '%'))
    {
        format!(
            "\"{}\"",
            escaped_pct.replace('\\', "\\\\").replace('"', "\\\"")
        )
    } else {
        escaped_pct
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Generate-only scheduler templates for Linux (`systemd --user`), Windows Task Scheduler,
/// and macOS (`launchd`). Never installs or registers any scheduled task on the host.
pub fn render_schedules(
    os: ScheduleOs,
    binary: &Path,
    workspace_root: &Path,
) -> ScheduleBundle {
    match os {
        ScheduleOs::Linux => render_linux_systemd(binary, workspace_root),
        ScheduleOs::Windows => render_windows_task_scheduler(binary, workspace_root),
        ScheduleOs::Macos => render_macos_launchd(binary, workspace_root),
    }
}

fn render_linux_systemd(binary: &Path, workspace_root: &Path) -> ScheduleBundle {
    let bin = systemd_quote(&clean_path_str(binary, false));
    let root = systemd_quote(&clean_path_str(workspace_root, false));

    let brief_service = format!(
        "\
[Unit]
Description=rusty-ai daily proactive brief (read-only)
After=network.target

[Service]
Type=oneshot
Environment=DSH_CUA_CONSENT=elicit
Environment=CUDA_VISIBLE_DEVICES=
ExecStart={bin} brief --root {root}
TimeoutStartSec=300
"
    );
    let brief_timer = "\
[Unit]
Description=Run rusty-ai daily proactive brief at 08:00

[Timer]
OnCalendar=*-*-* 08:00:00
Persistent=true
RandomizedDelaySec=120

[Install]
WantedBy=timers.target
"
    .to_owned();

    let reflect_service = format!(
        "\
[Unit]
Description=rusty-ai nightly memory reflection (branch proposal only)
After=network.target

[Service]
Type=oneshot
Environment=DSH_CUA_CONSENT=elicit
Environment=CUDA_VISIBLE_DEVICES=
ExecStart={bin} reflect --root {root}
TimeoutStartSec=600
"
    );
    let reflect_timer = "\
[Unit]
Description=Run rusty-ai nightly memory reflection at 02:00

[Timer]
OnCalendar=*-*-* 02:00:00
Persistent=true
RandomizedDelaySec=120

[Install]
WantedBy=timers.target
"
    .to_owned();

    ScheduleBundle {
        os: ScheduleOs::Linux,
        generate_only: true,
        files: vec![
            RenderedScheduleFile {
                filename: "rusty-ai-brief.service".to_owned(),
                install_hint: "~/.config/systemd/user/rusty-ai-brief.service".to_owned(),
                content: brief_service,
            },
            RenderedScheduleFile {
                filename: "rusty-ai-brief.timer".to_owned(),
                install_hint: "~/.config/systemd/user/rusty-ai-brief.timer".to_owned(),
                content: brief_timer,
            },
            RenderedScheduleFile {
                filename: "rusty-ai-reflect.service".to_owned(),
                install_hint: "~/.config/systemd/user/rusty-ai-reflect.service".to_owned(),
                content: reflect_service,
            },
            RenderedScheduleFile {
                filename: "rusty-ai-reflect.timer".to_owned(),
                install_hint: "~/.config/systemd/user/rusty-ai-reflect.timer".to_owned(),
                content: reflect_timer,
            },
        ],
        commands: vec![
            "systemctl --user daemon-reload".to_owned(),
            "systemctl --user enable --now rusty-ai-brief.timer rusty-ai-reflect.timer".to_owned(),
        ],
    }
}

fn render_windows_task_xml(description: &str, start_time: &str, binary: &str, args: &str, work_dir: &str) -> String {
    let desc = xml_escape(description);
    let bin = xml_escape(binary);
    let arg_xml = xml_escape(args);
    let dir = xml_escape(work_dir);
    format!(
        "\
<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">
  <RegistrationInfo>
    <Description>{desc}</Description>
  </RegistrationInfo>
  <Triggers>
    <CalendarTrigger>
      <StartBoundary>2026-01-01T{start_time}</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByDay>
        <DaysInterval>1</DaysInterval>
      </ScheduleByDay>
    </CalendarTrigger>
  </Triggers>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT10M</ExecutionTimeLimit>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context=\"Author\">
    <Exec>
      <Command>{bin}</Command>
      <Arguments>{arg_xml}</Arguments>
      <WorkingDirectory>{dir}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"
    )
}

fn render_windows_task_scheduler(binary: &Path, workspace_root: &Path) -> ScheduleBundle {
    let bin = clean_path_str(binary, true);
    let root = clean_path_str(workspace_root, true);
    let brief_xml = render_windows_task_xml(
        "rusty-ai daily proactive brief (read-only)",
        "08:00:00",
        &bin,
        &format!("brief --root \"{root}\""),
        &root,
    );
    let reflect_xml = render_windows_task_xml(
        "rusty-ai nightly memory reflection (proposal branch only)",
        "02:00:00",
        &bin,
        &format!("reflect --root \"{root}\""),
        &root,
    );
    ScheduleBundle {
        os: ScheduleOs::Windows,
        generate_only: true,
        files: vec![
            RenderedScheduleFile {
                filename: "RustyAI-Brief.xml".to_owned(),
                install_hint: "Import via schtasks /Create (generate-only; not registered)".to_owned(),
                content: brief_xml,
            },
            RenderedScheduleFile {
                filename: "RustyAI-Reflect.xml".to_owned(),
                install_hint: "Import via schtasks /Create (generate-only; not registered)".to_owned(),
                content: reflect_xml,
            },
        ],
        commands: vec![
            "schtasks /Create /TN \"RustyAI-Brief\" /XML \"RustyAI-Brief.xml\"".to_owned(),
            "schtasks /Create /TN \"RustyAI-Reflect\" /XML \"RustyAI-Reflect.xml\"".to_owned(),
        ],
    }
}

fn render_macos_plist(label: &str, hour: u8, minute: u8, binary: &str, subcmd: &str, root: &str) -> String {
    let bin = xml_escape(binary);
    let rt = xml_escape(root);
    format!(
        "\
<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>Label</key>
  <string>{label}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{bin}</string>
    <string>{subcmd}</string>
    <string>--root</string>
    <string>{rt}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>DSH_CUA_CONSENT</key>
    <string>elicit</string>
    <key>CUDA_VISIBLE_DEVICES</key>
    <string></string>
  </dict>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>{hour}</integer>
    <key>Minute</key>
    <integer>{minute}</integer>
  </dict>
  <key>RunAtLoad</key>
  <false/>
</dict>
</plist>
"
    )
}

fn render_macos_launchd(binary: &Path, workspace_root: &Path) -> ScheduleBundle {
    let bin = clean_path_str(binary, false);
    let root = clean_path_str(workspace_root, false);
    ScheduleBundle {
        os: ScheduleOs::Macos,
        generate_only: true,
        files: vec![
            RenderedScheduleFile {
                filename: "com.rusty-ai.brief.plist".to_owned(),
                install_hint: "~/Library/LaunchAgents/com.rusty-ai.brief.plist".to_owned(),
                content: render_macos_plist("com.rusty-ai.brief", 8, 0, &bin, "brief", &root),
            },
            RenderedScheduleFile {
                filename: "com.rusty-ai.reflect.plist".to_owned(),
                install_hint: "~/Library/LaunchAgents/com.rusty-ai.reflect.plist".to_owned(),
                content: render_macos_plist("com.rusty-ai.reflect", 2, 0, &bin, "reflect", &root),
            },
        ],
        commands: vec![
            "launchctl load ~/Library/LaunchAgents/com.rusty-ai.brief.plist".to_owned(),
            "launchctl load ~/Library/LaunchAgents/com.rusty-ai.reflect.plist".to_owned(),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_generate_only_schedules_for_all_platforms() {
        let bin = Path::new("/opt/rusty-ai/rusty-ai");
        let root = Path::new("/home/user/suiai");

        let linux = render_schedules(ScheduleOs::Linux, bin, root);
        assert!(linux.generate_only);
        assert_eq!(linux.files.len(), 4);
        assert!(linux.files[0].content.contains("DSH_CUA_CONSENT=elicit"));
        assert!(linux.files[0].content.contains("CUDA_VISIBLE_DEVICES="));
        assert!(linux.files[1].content.contains("Persistent=true"));
        assert!(linux.commands.iter().any(|c| c.contains("systemctl --user enable")));

        let win = render_schedules(
            ScheduleOs::Windows,
            Path::new(r"D:\Dev\suiai\agent\target\release\rusty-ai.exe"),
            Path::new(r"D:\Dev\suiai"),
        );
        assert!(win.generate_only);
        assert_eq!(win.files.len(), 2);
        assert!(win.files[0].content.contains("encoding=\"UTF-8\""));
        assert!(win.files[1].content.contains("encoding=\"UTF-8\""));
        assert!(win.files[0].content.contains("<StartWhenAvailable>true</StartWhenAvailable>"));
        assert!(win.files[0].content.contains("<WakeToRun>false</WakeToRun>"));
        assert!(win.commands.iter().any(|c| c.contains("schtasks /Create")));

        // systemd_quote escapes %, quotes, and backslashes safely.
        let special = render_schedules(
            ScheduleOs::Linux,
            Path::new("/opt/100% safe/\"rusty\"/rusty-ai"),
            Path::new("/home/user/ws"),
        );
        assert!(special.files[0].content.contains("100%% safe"));
        assert!(special.files[0].content.contains("\\\"rusty\\\""));

        let mac = render_schedules(ScheduleOs::Macos, bin, root);
        assert!(mac.generate_only);
        assert_eq!(mac.files.len(), 2);
        assert!(mac.files[0].content.contains("<key>StartCalendarInterval</key>"));
        assert!(mac.files[0].content.contains("DSH_CUA_CONSENT"));
        assert!(mac.commands.iter().any(|c| c.contains("launchctl load")));
    }
}
