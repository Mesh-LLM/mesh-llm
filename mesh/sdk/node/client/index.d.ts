import type { Inference as EmbeddedInference, Models } from '../index'

export { Models, OpenAIRequestError } from '../index'
export type {
  InferenceErrorDetails, MeshModel, MeshModelPage, MeshModelProvider, MeshModelQuery,
  Model, OpenAIRequestBody, OpenAIResponse, OpenAIStreamEvent
} from '../index'

export interface Inference extends Omit<EmbeddedInference, 'documentOcr'> {}
export declare const Inference: { readonly prototype: Inference }

export declare class Node {
  private constructor()
  static create(options?: { mode?: 'client'; joinTokens?: string[] }): Node
  readonly inference: Inference
  readonly models: Models
  start(): Promise<void>
  stop(): Promise<void>
  joinToken(token: string): Promise<void>
  status(): Promise<{ running: boolean; mode: 'client' }>
}
