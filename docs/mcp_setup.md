# Running the MCP servers in Claude Desktop (Windows)

Mandi AI has three MCP servers, all using the stdio transport. Claude Desktop starts each one
as a child process and talks to it over stdin/stdout.

| Server      | Tools                                                                                  | Database role               |
| ----------- | -------------------------------------------------------------------------------------- | --------------------------- |
| `market`    | `search_listings`, `get_comparables`, `get_price_stats`, `get_affordable_models`       | `mandi_readonly`            |
| `knowledge` | `list_covered_models`, `get_note_section`, `search_car_knowledge`, `search_scam_patterns` | `mandi_readonly`            |
| `users`     | `get_preferences`, `save_preferences`, `save_report`                                   | `mandi` (owner; it writes)  |

## 1. Before you start

1. Start Postgres: `docker compose up -d` (Docker Desktop must be running).
2. Apply the migrations, including 008 (read-only role) and 009 (preferences):
   `python db/migrate.py`
3. Install the SDK if needed: `pip install -r requirements.txt` (installs `mcp>=1.24,<2`).

The servers read `.env` from the project folder by absolute path, so Claude Desktop does not
need any `env` block. Don't put keys in the Claude Desktop config.

## 2. The config file

This machine runs the Microsoft Store version of Claude Desktop, so the config lives inside the
app's package folder, not in `%APPDATA%\Claude`:

```
C:\Users\M.AHMAD\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Roaming\Claude\claude_desktop_config.json
```

The safest way to open it is from the app: **Settings → Developer → Edit Config**. That opens
(and creates, if missing) the file Claude Desktop actually reads. Ignore the `Claude-3p` folder
next to it; it holds a different, enterprise setting.

Put this in the file. If the file already has an `mcpServers` block, add the three entries to it:

```json
{
  "mcpServers": {
    "market": {
      "command": "C:\\Users\\M.AHMAD\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "args": ["C:\\Users\\M.AHMAD\\Documents\\Agentic\\Mandi AI\\mcp_servers\\market\\server.py"]
    },
    "knowledge": {
      "command": "C:\\Users\\M.AHMAD\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "args": ["C:\\Users\\M.AHMAD\\Documents\\Agentic\\Mandi AI\\mcp_servers\\knowledge\\server.py"]
    },
    "users": {
      "command": "C:\\Users\\M.AHMAD\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "args": ["C:\\Users\\M.AHMAD\\Documents\\Agentic\\Mandi AI\\mcp_servers\\users\\server.py"]
    }
  }
}
```

Notes:

- Backslashes are doubled because this is JSON.
- The path to `Mandi AI` contains a space. That's fine: each argument is its own JSON string,
  so no extra quoting is needed.
- `command` is the full path to the Python that has `mcp` and `psycopg` installed. Check with
  `python -c "import sys; print(sys.executable)"`.

## 3. Restart Claude Desktop

Closing the window is not enough: Claude Desktop keeps running in the system tray, and it reads
the config only at startup.

1. Quit completely: right-click the Claude icon in the system tray (bottom right, next to the
   clock; it may be under the ^ arrow) and choose **Quit**. Or, in PowerShell:
   `Stop-Process -Name claude -Force`
2. Start Claude Desktop again from the Start menu.

## 4. Check that it worked

- **Settings → Developer** lists `market`, `knowledge` and `users` with the status *running*.
- In a new chat, the tools menu (the sliders icon under the message box) shows the three servers
  and their tools.
- Try: "What do 2016-2018 Honda Civics sell for in Karachi?" Claude should call
  `get_price_stats` and ask your permission first.

If a server shows *failed*, read its log:

```
C:\Users\M.AHMAD\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Roaming\Claude\logs\mcp-server-market.log
```

Common causes: Postgres isn't running (start Docker Desktop, then `docker compose up -d`),
migration 008 hasn't been applied (`password authentication failed for user "mandi_readonly"`),
or `command` points to a Python without `mcp` installed.

You can also test a server without Claude Desktop, using the MCP Inspector (needs Node.js):

```
npx @modelcontextprotocol/inspector python "C:\Users\M.AHMAD\Documents\Agentic\Mandi AI\mcp_servers\market\server.py"
```

## 5. After adding or changing a tool

Claude Desktop lists a server's tools once, when it starts the server. After a tool is added
or its arguments change (for example `get_affordable_models`, or new `search_listings`
filters), quit Claude Desktop completely from the system tray and start it again, as in
step 3. Nothing in the config file changes. Then check **Settings → Developer** shows the
server as *running*, and the tools menu lists the new tool. Try: "Which cars can I get for
35 lakh in Lahore?" It should call `get_affordable_models` (after asking your permission).
