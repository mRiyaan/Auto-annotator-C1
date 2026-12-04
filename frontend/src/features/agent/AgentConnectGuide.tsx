"use client";

import React, { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";

function Code({ children }: { children: React.ReactNode }) {
  return (
    <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-[11px] text-[#E4E4E7]">{children}</code>
  );
}

function Block({ children }: { children: string }) {
  return (
    <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg border border-[#1E1E22] bg-[#0A0A0C] p-3 font-mono text-[11px] leading-relaxed text-[#D4D4D8]">
      {children}
    </pre>
  );
}

function Section({
  title,
  defaultOpen = false,
  children,
}: {
  title: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="rounded-lg border border-[#1E1E22] bg-[#0D0D10]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium text-white"
      >
        {open ? <ChevronDown className="h-4 w-4 text-[#F2853F]" /> : <ChevronRight className="h-4 w-4 text-[#8A8A8E]" />}
        {title}
      </button>
      {open && <div className="space-y-2 px-4 pb-4 text-xs leading-relaxed text-[#A1A1AA]">{children}</div>}
    </div>
  );
}

/** The connection manual, shown on the Agent page (Connect your agent → Manual). */
export function AgentConnectGuide({
  port,
  hostname,
  mcpPath,
}: {
  port: number;
  hostname: string;
  mcpPath: string;
}) {
  const lan = `http://<this-computer's-IP>:${port}`;
  return (
    <div className="space-y-2">
      <p className="c1-kicker">Manual: connecting agents</p>

      <Section title="How it fits together (and how authentication works)" defaultOpen>
        <Block>{`Agent (Antigravity / Claude Code CLI / Copilot)            this backend
  signed in to its own account  ──MCP over HTTP──►  /mcp/projects/<project>
  (Google / Anthropic / GitHub)   + access token     │ same cv tools, queue, GPU locks
                                                      ├─ approvals → this page
                                                      └─ activity  → this page's log`}</Block>
        <p>There are two separate sign-ins:</p>
        <ul className="list-disc space-y-1 pl-5">
          <li>
            <b className="text-[#D4D4D8]">The agent&apos;s own account.</b> Antigravity uses your Google
            account, the Claude Code CLI your Claude account (or an API key), Copilot your GitHub account.
            You sign in inside that app as usual. This app never sees those credentials.
          </li>
          <li>
            <b className="text-[#D4D4D8]">Access to this app&apos;s cv tools.</b> An access token you create
            on this page, sent by the agent as <Code>Authorization: Bearer c1mcp_…</Code>. One token per
            agent and device is best, so you can revoke one without breaking the others.
          </li>
        </ul>
        <p>Rules the backend applies on every request:</p>
        <ul className="list-disc space-y-1 pl-5">
          <li>A valid token works from any device and any address, for the projects it is scoped to.</li>
          <li>
            Without a token, only an agent on this machine (localhost) may connect, unless “Require a
            token for agents on this computer too” is on.
          </li>
          <li>
            Tokens are stored only as SHA-256 hashes and shown once. “Used … from &lt;IP&gt;” shows where each
            token was last used. Revoking takes effect on the next request.
          </li>
          <li>
            Tokens and settings can only be managed from the machine running the backend. Opening this
            page from another device is view-only.
          </li>
          <li>
            The Roboflow key never leaves the backend, and approve, train, promote, label-rule and
            calibration actions still wait for Approve on this page.
          </li>
        </ul>
      </Section>

      <Section title="Claude Code: built in (runs inside this backend)">
        <ol className="list-decimal space-y-1 pl-5">
          <li>
            On the machine running the backend, sign in to Claude Code once: run <Code>claude</Code>, then{" "}
            <Code>/login</Code>. For a shared or team server, set <Code>ANTHROPIC_API_KEY</Code> in{" "}
            <Code>backend/.env</Code> instead.
          </li>
          <li>Pick <b>Claude Code</b> in “Connect your agent”. The buttons and the chat box start tasks directly.</li>
          <li>No MCP token is involved: the cv tools run in the same process.</li>
        </ol>
      </Section>

      <Section title="Claude Code CLI on this computer">
        <ol className="list-decimal space-y-1 pl-5">
          <li>Pick <b>Claude Code CLI</b>, then “On this computer”.</li>
          <li>Copy the command from step 3 and run it in a terminal:</li>
        </ol>
        <Block>{`claude mcp add-json cv '{"type":"http","url":"http://localhost:${port}${mcpPath}"}' --scope user`}</Block>
        <ol start={3} className="list-decimal space-y-1 pl-5">
          <li>
            Start <Code>claude</Code> and type <Code>/mcp</Code>: <Code>cv</Code> should be “connected” with
            its tools listed.
          </li>
          <li>
            Ask: <Code>Use the cv tools: get_project_context, then do the next pipeline step.</Code>
          </li>
        </ol>
      </Section>

      <Section title="Claude Code CLI on another device">
        <ol className="list-decimal space-y-1 pl-5">
          <li>
            On the backend machine, make the backend reachable on the network: stop it and start it with{" "}
            <Code>HOST=0.0.0.0 ./backend/run_backend.sh</Code> (or <Code>HOST=0.0.0.0 ./run.sh</Code>). Allow
            port {port} in the firewall, for example <Code>sudo ufw allow {port}/tcp</Code>.
          </li>
          <li>
            On this page (on the backend machine): pick <b>Claude Code CLI</b> → “On another device”, choose
            the address the device can reach, and <b>Create token</b>.
          </li>
          <li>Press <b>Test this address + token</b>.</li>
          <li>
            On the other device: install Claude Code, sign in with your own Claude account, and run the
            command from step 3, for example:
          </li>
        </ol>
        <Block>{`claude mcp add-json cv '{"type":"http","url":"${lan}${mcpPath}","headers":{"Authorization":"Bearer c1mcp_…"}}' --scope user`}</Block>
        <ol start={5} className="list-decimal space-y-1 pl-5">
          <li>
            In <Code>claude</Code>, run <Code>/mcp</Code> to check the connection, then ask it to work on the
            project. Its tool calls and approval requests appear on this page.
          </li>
          <li>
            The project folder (AGENTS.md, skills) stays on the backend machine. Remotely the agent reads the
            same content with <Code>get_project_context</Code>, <Code>read_skill</Code> and{" "}
            <Code>read_playbook</Code>.
          </li>
        </ol>
      </Section>

      <Section title="Antigravity on this computer or another device">
        <ol className="list-decimal space-y-1 pl-5">
          <li>Sign in to Antigravity with your Google account as usual.</li>
          <li>
            Pick <b>Antigravity</b> here and choose where it runs. For another device, start the backend with{" "}
            <Code>HOST=0.0.0.0</Code> first (see the Claude Code CLI section) and create a token.
          </li>
          <li>
            In Antigravity open the agent panel&apos;s <b>…</b> menu → <b>MCP Servers</b> →{" "}
            <b>Manage MCP Servers</b> → <b>View raw config</b>. That opens <Code>mcp_config.json</Code>{" "}
            (<Code>~/.gemini/config/mcp_config.json</Code>; older builds{" "}
            <Code>~/.gemini/antigravity/mcp_config.json</Code>; per workspace{" "}
            <Code>.agents/mcp_config.json</Code>).
          </li>
          <li>Merge in the config from step 3 (or use its download button), save, and press Refresh:</li>
        </ol>
        <Block>{`{
  "mcpServers": {
    "cv": {
      "serverUrl": "${lan}${mcpPath}",
      "headers": { "Authorization": "Bearer c1mcp_…" }
    }
  }
}`}</Block>
        <ol start={5} className="list-decimal space-y-1 pl-5">
          <li>
            The cv server should list its tools. If it shows 401 although the token is right, tick “Put the
            token in the URL” in step 3 and use that config instead.
          </li>
          <li>
            On the same computer, also open the project folder (step 4) as the workspace: Antigravity then loads
            AGENTS.md and the skills in <Code>.agents/skills/</Code> by itself.
          </li>
          <li>
            Ask the agent: <Code>Call get_project_context, read the vision-pipeline skill, and do the next step.</Code>
          </li>
        </ol>
      </Section>

      <Section title="Devices on other networks (home, office, cloud)">
        <ul className="list-disc space-y-1 pl-5">
          <li>
            <b className="text-[#D4D4D8]">Tailscale or another VPN</b> (simplest): install it on both machines and
            use the backend&apos;s VPN address (100.x.y.z). It appears in the address list automatically.
          </li>
          <li>
            <b className="text-[#D4D4D8]">A tunnel or reverse proxy</b> (Cloudflare Tunnel, ngrok, nginx with
            HTTPS): point it at port {port}, then enter its address as the <b>public URL</b> in step 1. The
            backend then accepts that hostname with a token.
          </li>
          <li>
            Always use a token from outside, and prefer HTTPS: on plain HTTP the token travels unencrypted.
          </li>
          <li>
            mDNS name on the local network: <Code>{`http://${hostname}.local:${port}`}</Code> (macOS, and Linux
            with Avahi).
          </li>
        </ul>
      </Section>

      <Section title="Troubleshooting">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[11px]">
            <thead className="text-[#8A8A8E]">
              <tr>
                <th className="py-1 pr-3 font-medium">What you see</th>
                <th className="py-1 font-medium">Fix</th>
              </tr>
            </thead>
            <tbody className="align-top text-[#A1A1AA]">
              {[
                ["“Not Found” on this page", "The backend is older than this page. Restart it."],
                [
                  "Connection refused / timeout",
                  `The backend listens on 127.0.0.1 only, or a firewall blocks port ${port}. Start it with HOST=0.0.0.0 and open the port.`,
                ],
                ["401 An access token is required", "Create a token and add the Authorization header (step 2 and 3)."],
                ["401 unknown or revoked", "The token was revoked or mistyped. Create a new one."],
                ["403 not valid for this project", "The token is scoped to other projects. Create one for this project or for all projects."],
                ["404 Unknown project", "The URL's project id is wrong or the project was deleted. Copy the config again."],
                ["Antigravity: 401 with a correct token", "Use “Put the token in the URL” in step 3."],
                [
                  "Claude Code: “Dynamic Client Registration rejected”",
                  "Claude Code got a 401 and tried OAuth sign-in, which this server does not offer: the token is missing or wrong. Re-add cv with the Authorization header from step 3.",
                ],
                ["Claude Code: cv “failed” in /mcp", "Run claude mcp get cv to check the URL and header; re-add it with the add-json command."],
                ["Agent connected but nothing here", "The log shows a session at the agent's first tool call. Ask it to call get_project_context."],
                ["Approval never arrives in the agent", "Approve or Decline on this page. Unanswered approvals are declined after 30 minutes."],
              ].map(([a, b]) => (
                <tr key={a} className="border-t border-[#1E1E22]">
                  <td className="py-1.5 pr-3 text-[#D4D4D8]">{a}</td>
                  <td className="py-1.5">{b}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
    </div>
  );
}
