import json

class CheckersMCPServer:
    """Implementação conceitual do Model Context Protocol (MCP) Server para Damas."""
    def __init__(self, game_controller):
        self.gc = game_controller

    def handle_request(self, json_rpc_payload):
        """Ponto de entrada de mensagens unificado do protocolo."""
        try:
            req = json.loads(json_rpc_payload)
            method = req.get("method")
            params = req.get("params", {})
            
            if method == "resources/list_board":
                return self._json_rpc_response(req.get("id"), {"board_ascii": self.gc.tabuleiro.renderizar_texto(), "board_json": self.gc.tabuleiro.renderizar_json()})
            elif method == "tools/get_legal_moves":
                movs = self.gc.obter_movimentos_globais_validos(params.get("player"))
                # Limpa chaves de objetos nativos do Python para saída estável JSON
                serializavel = {f"{k[0]},{k[1]}": [list(dest) for dest in v.keys()] for k, v in movs.items()}
                return self._json_rpc_response(req.get("id"), {"allowed_moves": serializavel})
            elif method == "tools/execute_move":
                sucesso = self.gc.executar_jogada(params["from"][0], params["from"][1], params["to"][0], params["to"][1])
                return self._json_rpc_response(req.get("id"), {"success": sucesso})
            else:
                return self._json_rpc_error(req.get("id"), -32601, "Método MCP não encontrado.")
        except Exception as e:
            return json.dumps({"jsonrpc": "2.0", "error": {"code": -32700, "message": str(e)}, "id": None})

    def _json_rpc_response(self, req_id, result):
        return json.dumps({"jsonrpc": "2.0", "result": result, "id": req_id})

    def _json_rpc_error(self, req_id, code, message):
        return json.dumps({"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": req_id})