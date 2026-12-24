const fs = require("fs");
const path = require("path");

const systemPrompt = fs.readFileSync(
  path.join(__dirname, "..", "prompts", "partner-system.v1.md"),
  "utf8"
);

module.exports = function ({ vars }) {
  return [
    { role: "system", content: systemPrompt },
    { role: "user", content: vars.user_request },
  ];
};
