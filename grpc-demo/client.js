const grpc = require("@grpc/grpc-js");
const protoLoader = require("@grpc/proto-loader");

const definition = protoLoader.loadSync("user.proto");
const proto = grpc.loadPackageDefinition(definition).user;

const client = new proto.UserService(
  "127.0.0.1:50051",
  grpc.credentials.createInsecure()
);

client.getUser({ id: 1 }, (error, user) => {
  if (error) {
    console.error(error);
    return;
  }

  console.log("User:", user);
});