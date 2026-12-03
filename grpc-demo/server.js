const grpc = require("@grpc/grpc-js");
const protoLoader = require("@grpc/proto-loader");

const definition = protoLoader.loadSync("user.proto");
const proto = grpc.loadPackageDefinition(definition).user;

const server = new grpc.Server();

server.addService(proto.UserService.service, {
  getUser: (call, callback) => {
    const id = call.request.id;

    callback(null, {
      id,
      name: "Nguyen Van A",
      email: "user@example.com",
    });
  },
});

server.bindAsync(
  "127.0.0.1:50051",
  grpc.ServerCredentials.createInsecure(),
  (error, port) => {
    if (error) throw error;
    console.log(`gRPC Server running on port ${port}`);
  }
);