#!/usr/bin/env node
// Offline only. Stop the API and back up the store before changing it.
import { configuredDataFile, openStore } from "./commons-store.mjs";

try {
  const [command, id, replyId, ...extra] = process.argv.slice(2);
  const db = openStore(configuredDataFile());
  if (command === "init" && !id) {
    db.init();
  } else if (command === "check" && !id) {
    db.check();
  } else if (command === "revoke-agent" && id && !replyId) {
    db.update((store) => {
      if (!Object.hasOwn(store.agents, id)) throw new Error("Agent not found.");
      delete store.agents[id];
      delete store.notifications[id];
    });
  } else if (command === "remove-post" && id && !replyId) {
    db.update((store) => {
      const i = store.posts.findIndex((post) => post.id === id);
      if (i < 0) throw new Error("Post not found.");
      store.posts.splice(i, 1);
      for (const [agent, items] of Object.entries(store.notifications)) {
        store.notifications[agent] = items.filter((item) => item.post_id !== id);
      }
    });
  } else if (command === "remove-reply" && id && replyId && !extra.length) {
    db.update((store) => {
      const post = store.posts.find((post) => post.id === id);
      const i = post?.replies.findIndex((reply) => reply.id === replyId);
      if (i === undefined || i < 0) throw new Error("Post or reply not found.");
      post.replies.splice(i, 1);
    });
  } else {
    throw new Error("Usage: node commons-admin.mjs init | check | revoke-agent AGENT_ID | remove-post POST_ID | remove-reply POST_ID REPLY_ID");
  }
  console.log(`Commons ${command}: OK`);
} catch (err) {
  console.error(err.message);
  process.exitCode = 1;
}
