/**
 * Voyage AI by MongoDB - client creation shared by all models
 */

import { VoyageAIClient } from 'voyageai';
import packageJson from '../package.json';

/**
 * Create the official Voyage SDK client for a model.
 *
 * - The API key comes from the config or from the `VOYAGE_API_KEY` environment variable.
 * - The SDK picks the API host from the key (`al-` keys use `https://ai.mongodb.com/v1`,
 *   all other keys use `https://api.voyageai.com/v1`). An explicit `baseUrl` always wins.
 * - Mastra is registered as a wrapper so Voyage can attribute traffic (`X-Voyage-Wrapper` header).
 *   The SDK itself sends `User-Agent` and the mandatory `X-Voyage-Model` header.
 */
export function createVoyageClient(config: { apiKey?: string; baseUrl?: string }): VoyageAIClient {
  const apiKey = config.apiKey || process.env.VOYAGE_API_KEY;
  if (!apiKey) {
    throw new Error('VoyageAI API key is required. Set VOYAGE_API_KEY environment variable or pass apiKey in config.');
  }

  const client = new VoyageAIClient({ apiKey, ...(config.baseUrl ? { baseUrl: config.baseUrl } : {}) });
  client.appendClientMetadata({ name: 'mastra', version: packageJson.version });
  return client;
}
