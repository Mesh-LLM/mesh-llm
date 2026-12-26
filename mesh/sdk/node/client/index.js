'use strict'

const { ClientNode } = require(`../native/${process.platform}-${process.arch}/mesh_llm_nodejs.node`)
const { ClientInference: Inference, OpenAIRequestError } = require('../inference')
const { Models } = require('../models')

class Node {
  constructor(handle) {
    this._handle = handle
    this.inference = new Inference(handle)
    this.models = new Models(handle)
  }

  static create(options = {}) {
    const { mode = 'client', joinTokens = [], ...unknown } = options
    if (mode !== 'client') throw new TypeError('Only client mode is available in the client-only addon')
    const unsupported = Object.keys(unknown)
    if (unsupported.length) throw new TypeError(`Unsupported client-only options: ${unsupported.join(', ')}`)
    return new Node(ClientNode.create(joinTokens))
  }

  start() { return this._handle.start() }
  stop() { return this._handle.stop() }
  joinToken(token) { return this._handle.joinToken(token) }

  async status() {
    return { running: await this._handle.running(), mode: 'client' }
  }
}

module.exports = { Node, Models, Inference, OpenAIRequestError }
